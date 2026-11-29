export function BrandLogo({ size = 28 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      className="brand-logo-svg"
      aria-hidden="true"
    >
      <path
        d="M5 10V5.5C5 5.22386 5.22386 5 5.5 5H10"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M18 5H22.5C22.7761 5 23 5.22386 23 5.5V10"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M23 18V22.5C23 22.7761 22.7761 23 22.5 23H18"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M10 23H5.5C5.22386 23 5 22.7761 5 22.5V18"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <path
        d="M14 8.5L19.5 14L14 19.5L8.5 14L14 8.5Z"
        fill="var(--accent)"
      />
      <circle cx="14" cy="14" r="2" fill="var(--ground)" />
    </svg>
  )
}
