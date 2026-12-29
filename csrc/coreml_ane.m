/* Zero-copy, GIL-releasing Objective-C CoreML ANE bridge for ZeroBerry on Apple Silicon.
 *
 * Called via ctypes from Python (which releases the GIL around C calls), allowing
 * Apple's Neural Engine (ANE) to run concurrently with PyTorch MPS on the GPU inside
 * a single process with zero multiprocessing/IPC overhead.
 */

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct CMANEModel {
  MLModel *model;
  int compute_units;
} CMANEModel;

static MLComputeUnits map_compute_units(int cu) {
  switch (cu) {
    case 0:
      return MLComputeUnitsCPUOnly;
    case 1:
      return MLComputeUnitsCPUAndGPU;
    case 2:
      return MLComputeUnitsCPUAndNeuralEngine;
    default:
      return MLComputeUnitsAll;
  }
}

/* Load a pre-compiled .mlmodelc directory (or compile a .mlpackage on the fly). */
void *cmane_load(const char *path, int compute_units) {
  @autoreleasepool {
    if (!path) return NULL;
    NSString *nsPath = [NSString stringWithUTF8String:path];
    if (!nsPath) return NULL;
    NSURL *url = [NSURL fileURLWithPath:nsPath];
    NSError *err = nil;
    NSURL *compiledUrl = url;
    if (![nsPath hasSuffix:@".mlmodelc"]) {
      compiledUrl = [MLModel compileModelAtURL:url error:&err];
      if (!compiledUrl || err) {
        fprintf(stderr, "[cmane] compileModelAtURL failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return NULL;
      }
    }
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = map_compute_units(compute_units);
    MLModel *model = [MLModel modelWithContentsOfURL:compiledUrl configuration:cfg error:&err];
    if (!model || err) {
      fprintf(stderr, "[cmane] modelWithContentsOfURL failed: %s\n",
              err ? err.localizedDescription.UTF8String : "unknown");
      return NULL;
    }
    CMANEModel *h = (CMANEModel *)calloc(1, sizeof(CMANEModel));
    if (!h) return NULL;
    h->model = model;
    h->compute_units = compute_units;
    return (void *)h;
  }
}

void cmane_free(void *handle) {
  if (!handle) return;
  @autoreleasepool {
    CMANEModel *h = (CMANEModel *)handle;
    h->model = nil;
    free(h);
  }
}

/* Run `n_batches` consecutive fixed-size `bs` batches of ANEAfterStateCore on ANE.
 *
 * Input memory layouts (C-contiguous float16 stored as uint16_t):
 *   tokens_fp16:  [n_batches, bs, d, 1, 253]
 *   leave_w_fp16: [n_batches, bs, 27, 1]
 *   np_w_fp16:    [n_batches, bs, 225, 1]
 * Output memory layouts (C-contiguous float32):
 *   out_wdl_fp32: [n_batches, bs, 3]
 *   out_sp_fp32:  [n_batches, bs]
 */
int cmane_predict_as_batches(
    void *handle,
    int n_batches,
    int bs,
    int d,
    const uint16_t *tokens_fp16,
    const uint16_t *leave_w_fp16,
    const uint16_t *np_w_fp16,
    float *out_wdl_fp32,
    float *out_sp_fp32) {
  if (!handle || n_batches <= 0 || bs <= 0 || d <= 0 || !tokens_fp16 || !leave_w_fp16 || !np_w_fp16 ||
      !out_wdl_fp32 || !out_sp_fp32) {
    return -1;
  }
  CMANEModel *h = (CMANEModel *)handle;

  @autoreleasepool {
    const size_t tok_elems = (size_t)bs * (size_t)d * 253;
    const size_t lw_elems = (size_t)bs * 27;
    const size_t nw_elems = (size_t)bs * 225;

    NSArray<NSNumber *> *tokShape = @[@(bs), @(d), @1, @253];
    NSArray<NSNumber *> *tokStrides = @[@(d * 253), @253, @253, @1];
    NSArray<NSNumber *> *lwShape = @[@(bs), @27, @1];
    NSArray<NSNumber *> *lwStrides = @[@27, @1, @1];
    NSArray<NSNumber *> *nwShape = @[@(bs), @225, @1];
    NSArray<NSNumber *> *nwStrides = @[@225, @1, @1];

    void (^noopDealloc)(void *) = ^(void *bytes) { (void)bytes; };
    NSError *err = nil;

    NSMutableArray<id<MLFeatureProvider>> *feats = [NSMutableArray arrayWithCapacity:(NSUInteger)n_batches];
    for (int bi = 0; bi < n_batches; bi++) {
      MLMultiArray *tokArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(tokens_fp16 + (size_t)bi * tok_elems)
                        shape:tokShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:tokStrides
                  deallocator:noopDealloc
                        error:&err];
      MLMultiArray *lwArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(leave_w_fp16 + (size_t)bi * lw_elems)
                        shape:lwShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:lwStrides
                  deallocator:noopDealloc
                        error:&err];
      MLMultiArray *nwArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(np_w_fp16 + (size_t)bi * nw_elems)
                        shape:nwShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:nwStrides
                  deallocator:noopDealloc
                        error:&err];
      if (!tokArr || !lwArr || !nwArr || err) {
        fprintf(stderr, "[cmane] MLMultiArray init failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -2;
      }

      MLDictionaryFeatureProvider *feat = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{
            @"tokens" : [MLFeatureValue featureValueWithMultiArray:tokArr],
            @"leave_w" : [MLFeatureValue featureValueWithMultiArray:lwArr],
            @"np_w" : [MLFeatureValue featureValueWithMultiArray:nwArr],
          }
                       error:&err];
      if (!feat || err) return -3;
      [feats addObject:feat];
    }

    id<MLBatchProvider> batchOut = nil;
    id<MLFeatureProvider> singleOut = nil;
    if (n_batches == 1) {
      singleOut = [h->model predictionFromFeatures:feats[0] error:&err];
      if (!singleOut || err) {
        fprintf(stderr, "[cmane] predictionFromFeatures failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -4;
      }
    } else {
      MLArrayBatchProvider *bp = [[MLArrayBatchProvider alloc] initWithFeatureProviderArray:feats];
      MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
      batchOut = [h->model predictionsFromBatch:bp options:opts error:&err];
      if (!batchOut || err || batchOut.count != n_batches) {
        fprintf(stderr, "[cmane] predictionsFromBatch failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -4;
      }
    }

    for (int bi = 0; bi < n_batches; bi++) {
      @autoreleasepool {
        id<MLFeatureProvider> out = (n_batches == 1) ? singleOut : [batchOut featuresAtIndex:bi];
        if (!out) return -4;

        MLMultiArray *wdlArr = [out featureValueForName:@"wdl"].multiArrayValue;
        MLMultiArray *spArr = [out featureValueForName:@"sp_raw"].multiArrayValue;
        if (!wdlArr || !spArr ||
            wdlArr.dataType != MLMultiArrayDataTypeFloat32 ||
            spArr.dataType != MLMultiArrayDataTypeFloat32 ||
            wdlArr.shape.count != 2 || spArr.shape.count != 1 ||
            wdlArr.shape[0].integerValue != bs || wdlArr.shape[1].integerValue != 3 ||
            spArr.shape[0].integerValue != bs) {
          return -5;
        }

        float *dstWdl = out_wdl_fp32 + (size_t)bi * (size_t)bs * 3;
        float *dstSp = out_sp_fp32 + (size_t)bi * (size_t)bs;

        /* Copy outputs via getBytesWithHandler (safe for IOSurface-backed ANE outputs; respects strides) */
        const NSInteger wdlS0 = wdlArr.strides[0].integerValue;
        const NSInteger wdlS1 = wdlArr.strides[1].integerValue;
        [wdlArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const float *srcWdl = (const float *)bytes;
          if (wdlS0 == 3 && wdlS1 == 1) {
            memcpy(dstWdl, srcWdl, (size_t)bs * 3 * sizeof(float));
          } else {
            for (int i = 0; i < bs; i++) {
              dstWdl[i * 3 + 0] = srcWdl[i * wdlS0 + 0 * wdlS1];
              dstWdl[i * 3 + 1] = srcWdl[i * wdlS0 + 1 * wdlS1];
              dstWdl[i * 3 + 2] = srcWdl[i * wdlS0 + 2 * wdlS1];
            }
          }
        }];
        const NSInteger spS0 = spArr.strides[0].integerValue;
        [spArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const float *srcSp = (const float *)bytes;
          if (spS0 == 1) {
            memcpy(dstSp, srcSp, (size_t)bs * sizeof(float));
          } else {
            for (int i = 0; i < bs; i++) {
              dstSp[i] = srcSp[i * spS0];
            }
          }
        }];
      }
    }
  }
  return 0;
}

/* Run `n_batches` consecutive fixed-size `bs` batches of sparse Q=35 ANEAfterStateCore on ANE.
 *
 * Input memory layouts (C-contiguous float16 stored as uint16_t):
 *   tokens_fp16:  [n_batches, bs, d, 1, 253]
 *   leave_w_fp16: [n_batches, bs, 27, 1]
 *   np_sel_fp16:  [n_batches, bs, 225, 7]
 *   np_w7_fp16:   [n_batches, bs, 7, 1]
 * Output memory layouts (C-contiguous float32):
 *   out_wdl_fp32: [n_batches, bs, 3]
 *   out_sp_fp32:  [n_batches, bs]
 */
int cmane_predict_as_sparse_batches(
    void *handle,
    int n_batches,
    int bs,
    int d,
    const uint16_t *tokens_fp16,
    const uint16_t *leave_w_fp16,
    const uint16_t *np_sel_fp16,
    const uint16_t *np_w7_fp16,
    float *out_wdl_fp32,
    float *out_sp_fp32) {
  if (!handle || n_batches <= 0 || bs <= 0 || d <= 0 || !tokens_fp16 || !leave_w_fp16 ||
      !np_sel_fp16 || !np_w7_fp16 || !out_wdl_fp32 || !out_sp_fp32) {
    return -1;
  }
  CMANEModel *h = (CMANEModel *)handle;

  @autoreleasepool {
    const size_t tok_elems = (size_t)bs * (size_t)d * 253;
    const size_t lw_elems = (size_t)bs * 27;
    const size_t nsel_elems = (size_t)bs * 225 * 7;
    const size_t nw7_elems = (size_t)bs * 7;

    NSArray<NSNumber *> *tokShape = @[@(bs), @(d), @1, @253];
    NSArray<NSNumber *> *tokStrides = @[@(d * 253), @253, @253, @1];
    NSArray<NSNumber *> *lwShape = @[@(bs), @27, @1];
    NSArray<NSNumber *> *lwStrides = @[@27, @1, @1];
    NSArray<NSNumber *> *nselShape = @[@(bs), @225, @7];
    NSArray<NSNumber *> *nselStrides = @[@(225 * 7), @7, @1];
    NSArray<NSNumber *> *nw7Shape = @[@(bs), @7, @1];
    NSArray<NSNumber *> *nw7Strides = @[@7, @1, @1];

    void (^noopDealloc)(void *) = ^(void *bytes) { (void)bytes; };
    NSError *err = nil;

    NSMutableArray<id<MLFeatureProvider>> *feats = [NSMutableArray arrayWithCapacity:(NSUInteger)n_batches];
    for (int bi = 0; bi < n_batches; bi++) {
      MLMultiArray *tokArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(tokens_fp16 + (size_t)bi * tok_elems)
                        shape:tokShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:tokStrides
                  deallocator:noopDealloc
                        error:&err];
      MLMultiArray *lwArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(leave_w_fp16 + (size_t)bi * lw_elems)
                        shape:lwShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:lwStrides
                  deallocator:noopDealloc
                        error:&err];
      MLMultiArray *nselArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(np_sel_fp16 + (size_t)bi * nsel_elems)
                        shape:nselShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:nselStrides
                  deallocator:noopDealloc
                        error:&err];
      MLMultiArray *nw7Arr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(np_w7_fp16 + (size_t)bi * nw7_elems)
                        shape:nw7Shape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:nw7Strides
                  deallocator:noopDealloc
                        error:&err];
      if (!tokArr || !lwArr || !nselArr || !nw7Arr || err) {
        fprintf(stderr, "[cmane] MLMultiArray init failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -2;
      }

      MLDictionaryFeatureProvider *feat = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{
            @"tokens" : [MLFeatureValue featureValueWithMultiArray:tokArr],
            @"leave_w" : [MLFeatureValue featureValueWithMultiArray:lwArr],
            @"np_sel" : [MLFeatureValue featureValueWithMultiArray:nselArr],
            @"np_w7" : [MLFeatureValue featureValueWithMultiArray:nw7Arr],
          }
                       error:&err];
      if (!feat || err) return -3;
      [feats addObject:feat];
    }

    id<MLBatchProvider> batchOut = nil;
    id<MLFeatureProvider> singleOut = nil;
    if (n_batches == 1) {
      singleOut = [h->model predictionFromFeatures:feats[0] error:&err];
      if (!singleOut || err) {
        fprintf(stderr, "[cmane] predictionFromFeatures failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -4;
      }
    } else {
      MLArrayBatchProvider *bp = [[MLArrayBatchProvider alloc] initWithFeatureProviderArray:feats];
      MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
      batchOut = [h->model predictionsFromBatch:bp options:opts error:&err];
      if (!batchOut || err || batchOut.count != n_batches) {
        fprintf(stderr, "[cmane] predictionsFromBatch failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return -4;
      }
    }

    for (int bi = 0; bi < n_batches; bi++) {
      @autoreleasepool {
        id<MLFeatureProvider> out = (n_batches == 1) ? singleOut : [batchOut featuresAtIndex:bi];
        if (!out) return -4;

        MLMultiArray *wdlArr = [out featureValueForName:@"wdl"].multiArrayValue;
        MLMultiArray *spArr = [out featureValueForName:@"sp_raw"].multiArrayValue;
        if (!wdlArr || !spArr ||
            wdlArr.dataType != MLMultiArrayDataTypeFloat32 ||
            spArr.dataType != MLMultiArrayDataTypeFloat32 ||
            wdlArr.shape.count != 2 || spArr.shape.count != 1 ||
            wdlArr.shape[0].integerValue != bs || wdlArr.shape[1].integerValue != 3 ||
            spArr.shape[0].integerValue != bs) {
          return -5;
        }

        float *dstWdl = out_wdl_fp32 + (size_t)bi * (size_t)bs * 3;
        float *dstSp = out_sp_fp32 + (size_t)bi * (size_t)bs;

        const NSInteger wdlS0 = wdlArr.strides[0].integerValue;
        const NSInteger wdlS1 = wdlArr.strides[1].integerValue;
        [wdlArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const float *srcWdl = (const float *)bytes;
          if (wdlS0 == 3 && wdlS1 == 1) {
            memcpy(dstWdl, srcWdl, (size_t)bs * 3 * sizeof(float));
          } else {
            for (int i = 0; i < bs; i++) {
              dstWdl[i * 3 + 0] = srcWdl[i * wdlS0 + 0 * wdlS1];
              dstWdl[i * 3 + 1] = srcWdl[i * wdlS0 + 1 * wdlS1];
              dstWdl[i * 3 + 2] = srcWdl[i * wdlS0 + 2 * wdlS1];
            }
          }
        }];
        const NSInteger spS0 = spArr.strides[0].integerValue;
        [spArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const float *srcSp = (const float *)bytes;
          if (spS0 == 1) {
            memcpy(dstSp, srcSp, (size_t)bs * sizeof(float));
          } else {
            for (int i = 0; i < bs; i++) {
              dstSp[i] = srcSp[i * spS0];
            }
          }
        }];
      }
    }
  }
  return 0;
}

/* Run `n_batches` consecutive fixed-size `bs` batches of ANEQTrunkCore on ANE.
 *
 * Input:  tokens_fp16:   [n_batches, bs, d, 1, 253] (float16)
 * Output: out_cls_fp16:  [n_batches, bs, d_q_hidden] (float16)
 *         out_sq_fp16:   [n_batches, bs, 225, d_sq_proj] (float16)
 *         out_tile_fp16: [n_batches, bs, 27, d_leave_ctx] (float16)
 */
int cmane_predict_q_trunk_batches(
    void *handle,
    int n_batches,
    int bs,
    int d,
    int d_q_hidden,
    int d_sq_proj,
    int d_leave_ctx,
    const uint16_t *tokens_fp16,
    uint16_t *out_cls_fp16,
    uint16_t *out_sq_fp16,
    uint16_t *out_tile_fp16) {
  if (!handle || n_batches <= 0 || bs <= 0 || d <= 0 || d_q_hidden <= 0 || d_sq_proj <= 0 ||
      d_leave_ctx <= 0 || !tokens_fp16 || !out_cls_fp16 || !out_sq_fp16 || !out_tile_fp16) {
    return -1;
  }
  CMANEModel *h = (CMANEModel *)handle;

  @autoreleasepool {
    const size_t tok_elems = (size_t)bs * (size_t)d * 253;
    const size_t cls_elems = (size_t)bs * (size_t)d_q_hidden;
    const size_t sq_elems = (size_t)bs * 225 * (size_t)d_sq_proj;
    const size_t tile_elems = (size_t)bs * 27 * (size_t)d_leave_ctx;

    NSArray<NSNumber *> *tokShape = @[@(bs), @(d), @1, @253];
    NSArray<NSNumber *> *tokStrides = @[@(d * 253), @253, @253, @1];
    void (^noopDealloc)(void *) = ^(void *bytes) { (void)bytes; };
    NSError *err = nil;

    NSMutableArray<id<MLFeatureProvider>> *feats = [NSMutableArray arrayWithCapacity:(NSUInteger)n_batches];
    for (int bi = 0; bi < n_batches; bi++) {
      MLMultiArray *tokArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(tokens_fp16 + (size_t)bi * tok_elems)
                        shape:tokShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:tokStrides
                  deallocator:noopDealloc
                        error:&err];
      if (!tokArr || err) return -2;

      MLDictionaryFeatureProvider *feat = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"tokens" : [MLFeatureValue featureValueWithMultiArray:tokArr]}
                       error:&err];
      if (!feat) return -3;
      [feats addObject:feat];
    }

    id<MLBatchProvider> batchOut = nil;
    id<MLFeatureProvider> singleOut = nil;
    if (n_batches == 1) {
      singleOut = [h->model predictionFromFeatures:feats[0] error:&err];
      if (!singleOut) return -4;
    } else {
      MLArrayBatchProvider *bp = [[MLArrayBatchProvider alloc] initWithFeatureProviderArray:feats];
      MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
      batchOut = [h->model predictionsFromBatch:bp options:opts error:&err];
      if (!batchOut || batchOut.count != n_batches) return -4;
    }

    for (int bi = 0; bi < n_batches; bi++) {
      @autoreleasepool {
        id<MLFeatureProvider> out = (n_batches == 1) ? singleOut : [batchOut featuresAtIndex:bi];
        if (!out) return -4;

        MLMultiArray *clsArr = [out featureValueForName:@"cls_h"].multiArrayValue;
        MLMultiArray *sqArr = [out featureValueForName:@"sq_q"].multiArrayValue;
        MLMultiArray *tileArr = [out featureValueForName:@"tile_ctx"].multiArrayValue;
        if (!clsArr || !sqArr || !tileArr ||
            clsArr.dataType != MLMultiArrayDataTypeFloat16 ||
            sqArr.dataType != MLMultiArrayDataTypeFloat16 ||
            tileArr.dataType != MLMultiArrayDataTypeFloat16 ||
            clsArr.shape.count != 2 || sqArr.shape.count != 3 || tileArr.shape.count != 3 ||
            clsArr.shape[0].integerValue != bs || clsArr.shape[1].integerValue != d_q_hidden ||
            sqArr.shape[0].integerValue != bs || sqArr.shape[1].integerValue != 225 ||
            sqArr.shape[2].integerValue != d_sq_proj ||
            tileArr.shape[0].integerValue != bs || tileArr.shape[1].integerValue != 27 ||
            tileArr.shape[2].integerValue != d_leave_ctx) {
          return -5;
        }

        /* Copy cls_h [bs, d_q_hidden] */
        uint16_t *dstCls = out_cls_fp16 + (size_t)bi * cls_elems;
        const NSInteger cS0 = clsArr.strides[0].integerValue;
        const NSInteger cS1 = clsArr.strides[1].integerValue;
        [clsArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const uint16_t *srcCls = (const uint16_t *)bytes;
          if (cS0 == d_q_hidden && cS1 == 1) {
            memcpy(dstCls, srcCls, cls_elems * sizeof(uint16_t));
          } else {
            for (int i = 0; i < bs; i++) {
              for (int j = 0; j < d_q_hidden; j++) {
                dstCls[(size_t)i * d_q_hidden + j] = srcCls[i * cS0 + j * cS1];
              }
            }
          }
        }];

        /* Copy sq_q [bs, 225, d_sq_proj] */
        uint16_t *dstSq = out_sq_fp16 + (size_t)bi * sq_elems;
        const NSInteger sS0 = sqArr.strides[0].integerValue;
        const NSInteger sS1 = sqArr.strides[1].integerValue;
        const NSInteger sS2 = sqArr.strides[2].integerValue;
        [sqArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const uint16_t *srcSq = (const uint16_t *)bytes;
          if (sS0 == 225 * d_sq_proj && sS1 == d_sq_proj && sS2 == 1) {
            memcpy(dstSq, srcSq, sq_elems * sizeof(uint16_t));
          } else {
            for (int i = 0; i < bs; i++) {
              for (int sq = 0; sq < 225; sq++) {
                if (sS2 == 1) {
                  memcpy(dstSq + ((size_t)i * 225 + sq) * d_sq_proj,
                         srcSq + i * sS0 + sq * sS1,
                         (size_t)d_sq_proj * sizeof(uint16_t));
                } else {
                  for (int j = 0; j < d_sq_proj; j++) {
                    dstSq[((size_t)i * 225 + sq) * d_sq_proj + j] =
                        srcSq[i * sS0 + sq * sS1 + j * sS2];
                  }
                }
              }
            }
          }
        }];

        /* Copy tile_ctx [bs, 27, d_leave_ctx] */
        uint16_t *dstTile = out_tile_fp16 + (size_t)bi * tile_elems;
        const NSInteger tS0 = tileArr.strides[0].integerValue;
        const NSInteger tS1 = tileArr.strides[1].integerValue;
        const NSInteger tS2 = tileArr.strides[2].integerValue;
        [tileArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const uint16_t *srcTile = (const uint16_t *)bytes;
          if (tS0 == 27 * d_leave_ctx && tS1 == d_leave_ctx && tS2 == 1) {
            memcpy(dstTile, srcTile, tile_elems * sizeof(uint16_t));
          } else {
            for (int i = 0; i < bs; i++) {
              for (int t = 0; t < 27; t++) {
                if (tS2 == 1) {
                  memcpy(dstTile + ((size_t)i * 27 + t) * d_leave_ctx,
                         srcTile + i * tS0 + t * tS1,
                         (size_t)d_leave_ctx * sizeof(uint16_t));
                } else {
                  for (int j = 0; j < d_leave_ctx; j++) {
                    dstTile[((size_t)i * 27 + t) * d_leave_ctx + j] =
                        srcTile[i * tS0 + t * tS1 + j * tS2];
                  }
                }
              }
            }
          }
        }];
      }
    }
  }
  return 0;
}

/* Run `n_batches` consecutive fixed-size `bs` batches of ZeroBerryEG0Net core on ANE.
 *
 * Input memory layouts (C-contiguous float16 stored as uint16_t):
 *   tokens_fp16:  [n_batches, bs, d, 1, 253]
 *   opp_w_fp16:   [n_batches, bs, 27, 1]
 *   mover_w_fp16: [n_batches, bs, 27, 1]
 * Output memory layout (C-contiguous float32):
 *   out_logits_fp32: [n_batches, bs, out_dim]
 */
int cmane_predict_eg0_batches(
    void *handle,
    int n_batches,
    int bs,
    int d,
    int out_dim,
    const uint16_t *tokens_fp16,
    const uint16_t *opp_w_fp16,
    const uint16_t *mover_w_fp16,
    float *out_logits_fp32) {
  if (!handle || n_batches <= 0 || bs <= 0 || d <= 0 || out_dim <= 0 || !tokens_fp16 ||
      !opp_w_fp16 || !mover_w_fp16 || !out_logits_fp32) {
    return -1;
  }
  CMANEModel *h = (CMANEModel *)handle;

  @autoreleasepool {
    const size_t tok_elems = (size_t)bs * (size_t)d * 253;
    const size_t rk_elems = (size_t)bs * 27;
    const size_t out_elems = (size_t)bs * (size_t)out_dim;

    NSArray<NSNumber *> *tokShape = @[@(bs), @(d), @1, @253];
    NSArray<NSNumber *> *tokStrides = @[@(d * 253), @253, @253, @1];
    NSArray<NSNumber *> *rkShape = @[@(bs), @27, @1];
    NSArray<NSNumber *> *rkStrides = @[@27, @1, @1];

    void (^noopDealloc)(void *) = ^(void *bytes) { (void)bytes; };
    NSError *err = nil;

    NSMutableArray<id<MLFeatureProvider>> *feats = [NSMutableArray arrayWithCapacity:(NSUInteger)n_batches];
    for (int bi = 0; bi < n_batches; bi++) {
      MLMultiArray *tokArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(tokens_fp16 + (size_t)bi * tok_elems)
                        shape:tokShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:tokStrides
                  deallocator:noopDealloc
                        error:&err];
      MLMultiArray *oppArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(opp_w_fp16 + (size_t)bi * rk_elems)
                        shape:rkShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:rkStrides
                  deallocator:noopDealloc
                        error:&err];
      MLMultiArray *movArr = [[MLMultiArray alloc]
          initWithDataPointer:(void *)(mover_w_fp16 + (size_t)bi * rk_elems)
                        shape:rkShape
                     dataType:MLMultiArrayDataTypeFloat16
                      strides:rkStrides
                  deallocator:noopDealloc
                        error:&err];
      if (!tokArr || !oppArr || !movArr || err) return -2;

      MLDictionaryFeatureProvider *feat = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{
            @"tokens" : [MLFeatureValue featureValueWithMultiArray:tokArr],
            @"opp_w" : [MLFeatureValue featureValueWithMultiArray:oppArr],
            @"mover_w" : [MLFeatureValue featureValueWithMultiArray:movArr],
          }
                       error:&err];
      if (!feat) return -3;
      [feats addObject:feat];
    }

    id<MLBatchProvider> batchOut = nil;
    id<MLFeatureProvider> singleOut = nil;
    if (n_batches == 1) {
      singleOut = [h->model predictionFromFeatures:feats[0] error:&err];
      if (!singleOut) return -4;
    } else {
      MLArrayBatchProvider *bp = [[MLArrayBatchProvider alloc] initWithFeatureProviderArray:feats];
      MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
      batchOut = [h->model predictionsFromBatch:bp options:opts error:&err];
      if (!batchOut || batchOut.count != n_batches) return -4;
    }

    for (int bi = 0; bi < n_batches; bi++) {
      @autoreleasepool {
        id<MLFeatureProvider> out = (n_batches == 1) ? singleOut : [batchOut featuresAtIndex:bi];
        if (!out) return -4;

        MLMultiArray *lgArr = [out featureValueForName:@"logits"].multiArrayValue;
        if (!lgArr ||
            lgArr.dataType != MLMultiArrayDataTypeFloat32 ||
            lgArr.shape.count != 2 ||
            lgArr.shape[0].integerValue != bs ||
            lgArr.shape[1].integerValue != out_dim) {
          return -5;
        }

        float *dst = out_logits_fp32 + (size_t)bi * out_elems;
        const NSInteger s0 = lgArr.strides[0].integerValue;
        const NSInteger s1 = lgArr.strides[1].integerValue;
        [lgArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
          (void)size;
          const float *src = (const float *)bytes;
          if (s0 == out_dim && s1 == 1) {
            memcpy(dst, src, out_elems * sizeof(float));
          } else {
            for (int i = 0; i < bs; i++) {
              if (s1 == 1) {
                memcpy(dst + (size_t)i * out_dim, src + i * s0, (size_t)out_dim * sizeof(float));
              } else {
                for (int j = 0; j < out_dim; j++) {
                  dst[(size_t)i * out_dim + j] = src[i * s0 + j * s1];
                }
              }
            }
          }
        }];
      }
    }
  }
  return 0;
}
