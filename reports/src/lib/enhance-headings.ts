const LINK_ICON_SVG =
  `<svg class="heading-icon-link" viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">` +
  `<path d="M6.5 9.5a3.5 3.5 0 0 0 4.95 0l2-2a3.5 3.5 0 0 0-4.95-4.95l-1.1 1.1"/>` +
  `<path d="M9.5 6.5a3.5 3.5 0 0 0-4.95 0l-2 2a3.5 3.5 0 0 0 4.95 4.95l1.1-1.1"/>` +
  `</svg>` +
  `<svg class="heading-icon-check" viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">` +
  `<path d="M3.2 8.4 6.5 11.7 12.8 4.8"/>` +
  `</svg>`;

function wrapHeadingContent(id: string, innerHtml: string): string {
  const plain = innerHtml.replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
  const escapedLabel = plain.replace(/"/g, "&quot;");
  return (
    `<a class="heading-anchor" href="#${id}" data-heading-anchor="${id}" aria-label="Copy link to ${escapedLabel}">` +
    `<span class="heading-anchor-text">${innerHtml}</span>` +
    `<span class="heading-anchor-icon" aria-hidden="true">${LINK_ICON_SVG}<span class="heading-anchor-tip" data-copy-tip>Copy link</span></span>` +
    `</a>`
  );
}

/**
 * Wraps every h2 (using its enclosing <section id="...">) and <h3 id="...">
 * inside a clickable anchor link that updates the URL hash and copies the link.
 */
export function enhanceReportHeadings(html: string): string {
  // 1. <section ... id="..."> followed by <h2>...</h2>
  let out = html.replace(
    /(<section\b[^>]*\bid="([^"]+)"[^>]*>\s*<h2\b[^>]*>)([\s\S]*?)(<\/h2>)/g,
    (_m, prefix: string, id: string, inner: string, suffix: string) =>
      `${prefix}${wrapHeadingContent(id, inner)}${suffix}`
  );

  // 2. <h3 ... id="...">...</h3>
  out = out.replace(
    /(<h3\b[^>]*\bid="([^"]+)"[^>]*>)([\s\S]*?)(<\/h3>)/g,
    (_m, prefix: string, id: string, inner: string, suffix: string) =>
      `${prefix}${wrapHeadingContent(id, inner)}${suffix}`
  );

  return out;
}
