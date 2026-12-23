/* Shared Zeroberry Technical Report Interactivity
 * 1. Sticky left TOC active-section tracking (IntersectionObserver + scroll fallback)
 * 2. Wide-figure TOC collision hide (gracefully fades .left-toc when overlapping any .wide-figure)
 * 3. Mobile/tablet inline sidenote toggles
 */

export function initReportUI(): void {
  // 1. Sticky Left TOC Active Tracking
  const tocLinks = Array.from(
    document.querySelectorAll<HTMLAnchorElement>(".left-toc a[href^='#']")
  );
  const headings = tocLinks
    .map((a) => {
      const href = a.getAttribute("href");
      const id = href ? href.slice(1) : "";
      return id ? document.getElementById(id) : null;
    })
    .filter((el): el is HTMLElement => el !== null);

  function setActiveToc(id: string): void {
    tocLinks.forEach((a) => {
      const match = a.getAttribute("href") === `#${id}`;
      a.classList.toggle("is-active", match);
      if (match) {
        a.setAttribute("aria-current", "location");
      } else {
        a.removeAttribute("aria-current");
      }
    });
  }

  const updateActiveHeading = (): void => {
    if (headings.length === 0) return;
    const scrollTop = window.scrollY;
    const offset = 130;
    let current = headings[0].id;
    for (const el of headings) {
      const top = el.getBoundingClientRect().top + scrollTop;
      if (top <= scrollTop + offset) {
        current = el.id;
      }
    }
    setActiveToc(current);
  };

  if (headings.length > 0 && "IntersectionObserver" in window) {
    const io = new IntersectionObserver(() => updateActiveHeading(), {
      rootMargin: "-15% 0px -70% 0px",
      threshold: [0, 1],
    });
    headings.forEach((h) => io.observe(h));
  }

  // 2. Wide-Figure TOC Collision Hide
  const tocEl = document.querySelector<HTMLElement>(".left-toc");
  const wideFigures = Array.from(document.querySelectorAll<HTMLElement>(".wide-figure"));

  function checkTocCollision(): void {
    if (!tocEl || wideFigures.length === 0) return;
    const style = window.getComputedStyle(tocEl);
    if (style.display === "none") {
      tocEl.classList.remove("toc-hidden");
      return;
    }

    const tocRect = tocEl.getBoundingClientRect();
    const padX = 16;
    const padY = 20;
    let overlaps = false;

    for (const fig of wideFigures) {
      const figRect = fig.getBoundingClientRect();
      const verticalOverlap =
        figRect.top < tocRect.bottom + padY && figRect.bottom > tocRect.top - padY;
      const horizontalOverlap = figRect.left < tocRect.right + padX;
      if (verticalOverlap && horizontalOverlap) {
        overlaps = true;
        break;
      }
    }
    tocEl.classList.toggle("toc-hidden", overlaps);
  }

  let rafPending = false;
  function onScrollOrResize(): void {
    if (rafPending) return;
    rafPending = true;
    window.requestAnimationFrame(() => {
      rafPending = false;
      updateActiveHeading();
      checkTocCollision();
    });
  }

  window.addEventListener("scroll", onScrollOrResize, { passive: true });
  window.addEventListener("resize", onScrollOrResize, { passive: true });
  updateActiveHeading();
  checkTocCollision();

  // 3. Inline Sidenote Toggles on Narrow Screens (< 1240px)
  const sidenoteBtns = Array.from(document.querySelectorAll<HTMLButtonElement>(".sidenote-ref"));
  sidenoteBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("aria-controls");
      const note = targetId ? document.getElementById(targetId) : null;
      if (!note) return;
      const expanded = note.classList.toggle("is-open");
      btn.setAttribute("aria-expanded", String(expanded));
    });
  });

  // 4. Clickable Heading Anchors (update URL hash & copy section link)
  const copyTimers = new WeakMap<HTMLElement, number>();

  async function copyText(text: string): Promise<boolean> {
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Fall through to legacy copy fallback
      }
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }

  const headingAnchors = Array.from(
    document.querySelectorAll<HTMLAnchorElement>("a.heading-anchor[data-heading-anchor]")
  );
  headingAnchors.forEach((anchor) => {
    anchor.addEventListener("click", (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
        return;
      }
      e.preventDefault();
      const id = anchor.dataset.headingAnchor;
      if (!id) return;

      const url = new URL(`#${id}`, window.location.href).toString();
      window.history.replaceState(null, "", `#${id}`);

      void copyText(url).then((copied) => {
        if (!copied) return;
        const tip = anchor.querySelector<HTMLElement>("[data-copy-tip]");
        anchor.classList.add("is-copied");
        if (tip) tip.textContent = "Copied";

        const prev = copyTimers.get(anchor);
        if (prev !== undefined) window.clearTimeout(prev);
        const timer = window.setTimeout(() => {
          anchor.classList.remove("is-copied");
          if (tip) tip.textContent = "Copy link";
          copyTimers.delete(anchor);
        }, 1600);
        copyTimers.set(anchor, timer);
      });
    });
  });
}
