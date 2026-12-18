import React, { useId } from "react";

interface ZeroberryLogoProps {
  theme?: "light" | "dark";
  className?: string;
}

const PALETTES = {
  light: {
    leaf: "#0e9972",
    tw: "#c9382b",
    dw: "#eb8a7e",
    tl: "#0155bf",
    dl: "#7cb0ef",
    star: "#861b12",
  },
  dark: {
    leaf: "#1db885",
    tw: "#d93860",
    dw: "#f288b6",
    tl: "#3b6de0",
    dl: "#6ec5f5",
    star: "#7a1339",
  },
} as const;

export const ZeroberryLogo: React.FC<ZeroberryLogoProps> = ({
  theme = "dark",
  className = "w-9 h-9",
}) => {
  const uid = useId();
  const cellId = `${uid}-cell`;
  const leafId = `${uid}-leaf`;
  const wingId = `${uid}-wing`;
  const c = PALETTES[theme];

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="-645 0 1290 1290"
      role="img"
      aria-label="Zeroberry"
      className={className}
    >
      <defs>
        <path id={cellId} d="M0-111 96-55.5V55.5L0 111-96 55.5V-55.5Z" />
        <path id={leafId} d="M6 263 53 142 386 27 285 206 104 317 39 280 264 112 15 271Z" />
        <path id={wingId} d="M105 472 201 527.5V638.5L105 694 55 665 89 645.4V542.6L40 514.4Z" />
      </defs>
      <g transform="translate(-40 25) rotate(12 0 595)">
        <g fill={c.leaf}>
          <use href={`#${leafId}`} />
          <path d="M-6 263 -65 133 -275 65 -222 230 -104 317 -39 280 -207 130 -15 271Z" />
        </g>
        <g fill={c.tw}>
          <use href={`#${cellId}`} x="-210" y="401" />
          <use href={`#${cellId}`} x="210" y="401" />
          <use href={`#${cellId}`} x="-210" y="765" />
          <use href={`#${cellId}`} x="210" y="765" />
          <use href={`#${cellId}`} y="1129" />
        </g>
        <g fill={c.dw}>
          <path d="M0 290 96 345.5V456.5L0 497-96 456.5V345.5Z" />
          <path
            d="M0 512.5 71 553.5V635.5L0 676.5-71 635.5V553.5Z"
            transform="translate(0 2)"
          />
          <use href={`#${cellId}`} x="-105" y="947" />
          <use href={`#${cellId}`} x="105" y="947" />
        </g>
        <g fill={c.tl}>
          <use href={`#${wingId}`} />
          <use href={`#${wingId}`} transform="scale(-1 1)" />
        </g>
        <g fill={c.dl}>
          <use href={`#${cellId}`} x="-315" y="583" />
          <use href={`#${cellId}`} x="315" y="583" />
          <path d="M0 699 37 677.6 96 711.5V820.5L0 876-96 820.5V711.5L-37 677.6Z" />
        </g>
        <path
          fill={c.star}
          d="M0 539 13 578.5H54.5L21 603 33.7 642.5 0 618-33.7 642.5-21 603-54.5 578.5H-13Z"
        />
      </g>
    </svg>
  );
};
