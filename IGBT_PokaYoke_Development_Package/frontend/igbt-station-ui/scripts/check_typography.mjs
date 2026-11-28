import fs from "node:fs"
import path from "node:path"

const FRONTEND_ROOT = path.resolve(import.meta.dirname, "..")
const SRC_ROOT = path.join(FRONTEND_ROOT, "src")

const ALLOWED_PX = new Set([14, 16, 24])
const ALLOWED_REM = new Set([0.875, 1, 1.5])
const ALLOWED_WEIGHTS = new Set(["400", "600"])

function walkFiles(dir, exts, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      const rel = path.relative(SRC_ROOT, full).replace(/\\/g, "/")
      if (rel === "__tests__" || rel === "test" || rel.startsWith("assets/")) continue
      walkFiles(full, exts, out)
    } else if (exts.some((ext) => entry.name.endsWith(ext))) {
      out.push(full)
    }
  }
  return out
}

function stripCssComments(source) {
  return source.replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, " "))
}

function lineNumberAt(text, index) {
  let line = 1
  for (let i = 0; i < index; i++) {
    if (text.charCodeAt(i) === 10) line++
  }
  return line
}

const violations = []

// 1. Validate @theme inline typography locks in src/index.css
const indexCssPath = path.join(SRC_ROOT, "index.css")
const indexCss = fs.readFileSync(indexCssPath, "utf8")
const expectedThemeTokens = new Map([
  ["--text-xs", "0.875rem"],
  ["--text-sm", "0.875rem"],
  ["--text-base", "1rem"],
  ["--text-lg", "1rem"],
  ["--text-xl", "1.5rem"],
  ["--text-2xl", "1.5rem"],
  ["--text-3xl", "1.5rem"],
  ["--text-4xl", "1.5rem"],
  ["--text-5xl", "1.5rem"],
  ["--font-weight-thin", "400"],
  ["--font-weight-extralight", "400"],
  ["--font-weight-light", "400"],
  ["--font-weight-normal", "400"],
  ["--font-weight-medium", "600"],
  ["--font-weight-semibold", "600"],
  ["--font-weight-bold", "600"],
  ["--font-weight-extrabold", "600"],
  ["--font-weight-black", "600"],
])

for (const [token, expected] of expectedThemeTokens.entries()) {
  const re = new RegExp(`${token}\\s*:\\s*([^;]+);`)
  const m = re.exec(indexCss)
  if (!m || m[1].trim() !== expected) {
    violations.push(`src/index.css: @theme lock broken for ${token} (expected ${expected}, got ${m ? m[1].trim() : "missing"})`)
  }
}

// 2. Scan CSS files for strict font-size (14/16/24px) & font-weight (400/600)
const cssFiles = walkFiles(SRC_ROOT, [".css"])
for (const file of cssFiles) {
  const rel = path.relative(FRONTEND_ROOT, file).replace(/\\/g, "/")
  const stripped = stripCssComments(fs.readFileSync(file, "utf8"))

  for (const m of stripped.matchAll(/font-size\s*:\s*([^;}{]+);/g)) {
    const val = m[1].replace(/\s*!important\s*$/i, "").trim()
    if (val === "inherit" || val.startsWith("var(")) continue
    const px = /^([0-9]+(?:\.[0-9]+)?)px$/.exec(val)
    const rem = /^([0-9]+(?:\.[0-9]+)?)rem$/.exec(val)
    if (px) {
      if (!ALLOWED_PX.has(Number(px[1]))) {
        violations.push(`${rel}:${lineNumberAt(stripped, m.index)} disallowed CSS font-size: ${val}`)
      }
    } else if (rem) {
      if (!ALLOWED_REM.has(Number(rem[1]))) {
        violations.push(`${rel}:${lineNumberAt(stripped, m.index)} disallowed CSS font-size: ${val}`)
      }
    } else {
      violations.push(`${rel}:${lineNumberAt(stripped, m.index)} non-standard CSS font-size: ${val}`)
    }
  }

  for (const m of stripped.matchAll(/font-weight\s*:\s*([^;}{]+);/g)) {
    const val = m[1].replace(/\s*!important\s*$/i, "").trim()
    if (val === "inherit" || val.startsWith("var(")) continue
    if (!ALLOWED_WEIGHTS.has(val)) {
      violations.push(`${rel}:${lineNumberAt(stripped, m.index)} disallowed CSS font-weight: ${val}`)
    }
  }
}

// 3. Scan TS/TSX source files for arbitrary Tailwind text-[...] and inline style fontSize / fontWeight
const tsFiles = walkFiles(SRC_ROOT, [".ts", ".tsx"])
for (const file of tsFiles) {
  const rel = path.relative(FRONTEND_ROOT, file).replace(/\\/g, "/")
  const text = fs.readFileSync(file, "utf8")

  for (const m of text.matchAll(/text-\[([0-9]+(?:\.[0-9]+)?)(px|rem)\]/g)) {
    const num = Number(m[1])
    const unit = m[2]
    const ok = unit === "px" ? ALLOWED_PX.has(num) : ALLOWED_REM.has(num)
    if (!ok) {
      violations.push(`${rel}:${lineNumberAt(text, m.index)} disallowed Tailwind class text-[${m[1]}${unit}]`)
    }
  }

  for (const m of text.matchAll(/fontSize\s*:\s*(?:"([0-9.]+)(px|rem)"|'([0-9.]+)(px|rem)'|([0-9.]+))/g)) {
    const rawNum = m[1] ?? m[3] ?? m[5]
    const unit = m[2] ?? m[4] ?? "px"
    const num = Number(rawNum)
    const ok = unit === "px" ? ALLOWED_PX.has(num) : ALLOWED_REM.has(num)
    if (!ok) {
      violations.push(`${rel}:${lineNumberAt(text, m.index)} disallowed inline fontSize: ${rawNum}${unit}`)
    }
  }

  for (const m of text.matchAll(/fontWeight\s*:\s*["']?([0-9]{3})["']?/g)) {
    if (!ALLOWED_WEIGHTS.has(m[1])) {
      violations.push(`${rel}:${lineNumberAt(text, m.index)} disallowed inline fontWeight: ${m[1]}`)
    }
  }
}

if (violations.length > 0) {
  console.error(`[TYPOGRAPHY] FAIL: ${violations.length} violation(s) found:`)
  for (const v of violations) console.error(`  - ${v}`)
  process.exit(1)
}

console.log(
  `[TYPOGRAPHY] PASS: ${cssFiles.length} CSS + ${tsFiles.length} TS/TSX files verified (14/16/24px sizes, 400/600 weights, 18 @theme tokens locked).`
)
