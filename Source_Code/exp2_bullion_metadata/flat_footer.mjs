// Flat, Bullion-style footer for Experiment 2.
//
// Our implementation of the idea in Section 2.3 of Bullion: the footer is plain fixed-width
// arrays, so a reader binary-searches for one column and reads its byte range directly instead
// of deserialising the whole footer first. Not the authors' code.
//
// Layout, all little-endian:
// - header: magic "FLATFTR1" (8 bytes), num_rows u64, num_columns u32, num_row_groups u32,
//   off_lookup u32, off_columns u32, off_chunks u32, off_names u32
// - lookup: num_columns x { name_hash u32, column_index u32 }, sorted by name_hash
// - columns: num_columns x { name_offset u32, name_length u16, type u8, pad u8 }
// - chunks: num_row_groups x num_columns x { offset u64, size u32, num_values u32 }
// - names: UTF-8 bytes of all column names
// The file ends with the footer bytes, footer_length u32 and the magic "FLATFTR1".

export const MAGIC = 'FLATFTR1'
const HEADER = 40
const enc = new TextEncoder()

// Hashes bytes with 32-bit FNV-1a
export function fnv1a(bytes) {
  let h = 0x811c9dc5
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i]
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

// Serialises {numRows, columns: [{name, type}], rowGroups: [[{offset, size, numValues}]]} into a
// flat footer, followed by its length and the magic
export function writeFlatFooter(meta) {
  const C = meta.columns.length
  const G = meta.rowGroups.length
  const names = meta.columns.map(c => enc.encode(c.name))
  const namesLen = names.reduce((a, b) => a + b.length, 0)
  const offLookup = HEADER
  const offColumns = offLookup + 8 * C
  const offChunks = offColumns + 8 * C
  const offNames = offChunks + 16 * C * G
  const total = offNames + namesLen
  const buf = new Uint8Array(total + 12)
  const view = new DataView(buf.buffer)
  buf.set(enc.encode(MAGIC), 0)
  view.setBigUint64(8, BigInt(meta.numRows), true)
  view.setUint32(16, C, true)
  view.setUint32(20, G, true)
  view.setUint32(24, offLookup, true)
  view.setUint32(28, offColumns, true)
  view.setUint32(32, offChunks, true)
  view.setUint32(36, offNames, true)

  // Lookup array sorted by name hash, then column index
  const order = names.map((n, i) => [fnv1a(n), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1])
  order.forEach(([h, i], k) => {
    view.setUint32(offLookup + 8 * k, h, true)
    view.setUint32(offLookup + 8 * k + 4, i, true)
  })
  let pos = 0
  names.forEach((n, i) => {
    view.setUint32(offColumns + 8 * i, pos, true)
    view.setUint16(offColumns + 8 * i + 4, n.length, true)
    view.setUint8(offColumns + 8 * i + 6, meta.columns[i].type)
    buf.set(n, offNames + pos)
    pos += n.length
  })
  for (let g = 0; g < G; g++) {
    for (let i = 0; i < C; i++) {
      const ch = meta.rowGroups[g][i]
      const o = offChunks + 16 * (g * C + i)
      view.setBigUint64(o, BigInt(ch.offset), true)
      view.setUint32(o + 8, ch.size, true)
      view.setUint32(o + 12, ch.numValues, true)
    }
  }
  view.setUint32(total, total, true)
  buf.set(enc.encode(MAGIC), total + 4)
  return buf
}

// Finds one column by name in footer bytes (without the trailing length and magic). Touches only a
// binary search of the lookup array, one column record and one chunk record per row group.
export function lookupFlat(footer, name) {
  const view = new DataView(footer.buffer, footer.byteOffset, footer.byteLength)
  const C = view.getUint32(16, true)
  const G = view.getUint32(20, true)
  const offLookup = view.getUint32(24, true)
  const offColumns = view.getUint32(28, true)
  const offChunks = view.getUint32(32, true)
  const offNames = view.getUint32(36, true)
  const target = enc.encode(name)
  const h = fnv1a(target)
  let lo = 0
  let hi = C
  // Binary-searches for the first entry with this hash
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (view.getUint32(offLookup + 8 * mid, true) < h) lo = mid + 1
    else hi = mid
  }
  // Walks the entries with this hash and compares names to rule out collisions
  for (let k = lo; k < C && view.getUint32(offLookup + 8 * k, true) === h; k++) {
    const i = view.getUint32(offLookup + 8 * k + 4, true)
    const nOff = view.getUint32(offColumns + 8 * i, true)
    const nLen = view.getUint16(offColumns + 8 * i + 4, true)
    if (nLen !== target.length) continue
    let same = true
    for (let b = 0; b < nLen; b++) {
      if (footer[offNames + nOff + b] !== target[b]) { same = false; break }
    }
    if (!same) continue
    const chunks = []
    for (let g = 0; g < G; g++) {
      const o = offChunks + 16 * (g * C + i)
      chunks.push({ offset: Number(view.getBigUint64(o, true)), size: view.getUint32(o + 8, true), numValues: view.getUint32(o + 12, true) })
    }
    return { index: i, type: view.getUint8(offColumns + 8 * i + 6), chunks }
  }
  return null
}
