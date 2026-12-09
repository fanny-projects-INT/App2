/*
 * Small, safe Markdown renderer for assistant answers (2026-12-04): headings, paragraphs,
 * lists, tables, fenced code, quotes, bold / italic / inline code / links. Builds React
 * elements only (no innerHTML), so model output can never inject markup.
 */
import type { ReactNode } from 'react'

function inline(text: string, key = 'i'): ReactNode[] {
  const nodes: ReactNode[] = []
  const pattern = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\*[^*\s][^*]*\*)|(\[[^\]]+\]\((https?:\/\/[^)\s]+)\))/g
  let last = 0
  let match: RegExpExecArray | null
  let index = 0
  while ((match = pattern.exec(text))) {
    if (match.index > last) nodes.push(text.slice(last, match.index))
    const token = match[0]
    const id = `${key}-${index++}`
    if (match[1]) nodes.push(<code key={id}>{token.slice(1, -1)}</code>)
    else if (match[2]) nodes.push(<strong key={id}>{inline(token.slice(2, -2), id)}</strong>)
    else if (match[3]) nodes.push(<em key={id}>{inline(token.slice(1, -1), id)}</em>)
    else if (match[4]) {
      const label = token.slice(1, token.indexOf(']('))
      nodes.push(<a key={id} href={match[5]} target="_blank" rel="noreferrer noopener">{label}</a>)
    }
    last = match.index + token.length
  }
  if (last < text.length) nodes.push(text.slice(last))
  return nodes
}

const splitRow = (line: string) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim())
const isTableRule = (line: string) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line)

export function Markdown({ text }: { text: string }) {
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const blocks: ReactNode[] = []
  let i = 0
  let key = 0
  while (i < lines.length) {
    const line = lines[i]
    if (!line.trim()) { i += 1; continue }
    const fence = line.match(/^\s*```(\w*)/)
    if (fence) {
      const body: string[] = []
      i += 1
      while (i < lines.length && !/^\s*```/.test(lines[i])) { body.push(lines[i]); i += 1 }
      i += 1
      blocks.push(<pre key={key++}><code>{body.join('\n')}</code></pre>)
      continue
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/)
    if (heading) {
      const level = Math.min(heading[1].length + 2, 6)
      const Tag = `h${level}` as 'h3'
      blocks.push(<Tag key={key++}>{inline(heading[2])}</Tag>)
      i += 1
      continue
    }
    if (line.includes('|') && i + 1 < lines.length && isTableRule(lines[i + 1])) {
      const head = splitRow(line)
      const rows: string[][] = []
      i += 2
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) { rows.push(splitRow(lines[i])); i += 1 }
      blocks.push(
        <div className="md-table" key={key++}><table>
          <thead><tr>{head.map((cell, c) => <th key={c}>{inline(cell)}</th>)}</tr></thead>
          <tbody>{rows.map((row, r) => <tr key={r}>{head.map((_, c) => <td key={c}>{inline(row[c] ?? '')}</td>)}</tr>)}</tbody>
        </table></div>,
      )
      continue
    }
    if (/^\s*([-*•]|\d+[.)])\s+/.test(line)) {
      const ordered = /^\s*\d+[.)]\s+/.test(line)
      const items: string[] = []
      while (i < lines.length && /^\s*([-*•]|\d+[.)])\s+/.test(lines[i])) {
        let item = lines[i].replace(/^\s*([-*•]|\d+[.)])\s+/, '')
        i += 1
        while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*([-*•]|\d+[.)])\s+/.test(lines[i])) { item += ` ${lines[i].trim()}`; i += 1 }
        items.push(item)
      }
      const List = ordered ? 'ol' : 'ul'
      blocks.push(<List key={key++}>{items.map((item, n) => <li key={n}>{inline(item)}</li>)}</List>)
      continue
    }
    if (/^\s*>/.test(line)) {
      const quote: string[] = []
      while (i < lines.length && /^\s*>/.test(lines[i])) { quote.push(lines[i].replace(/^\s*>\s?/, '')); i += 1 }
      blocks.push(<blockquote key={key++}>{inline(quote.join(' '))}</blockquote>)
      continue
    }
    if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) { blocks.push(<hr key={key++} />); i += 1; continue }
    const paragraph: string[] = []
    while (i < lines.length && lines[i].trim() && !/^\s*(```|#{1,4}\s|[-*•]\s|\d+[.)]\s|>)/.test(lines[i])
      && !(lines[i].includes('|') && i + 1 < lines.length && isTableRule(lines[i + 1]))) {
      paragraph.push(lines[i]); i += 1
    }
    if (!paragraph.length) { paragraph.push(line); i += 1 }
    blocks.push(<p key={key++}>{paragraph.flatMap((part, n) => (n ? [<br key={`b${n}`} />, ...inline(part, `p${n}`)] : inline(part, `p${n}`)))}</p>)
  }
  return <div className="md">{blocks}</div>
}
