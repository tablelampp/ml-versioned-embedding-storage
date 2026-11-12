// Experiment 2: metadata cost of finding one column in a very wide table.
//
// Published claim (Bullion, Section 2.3, Figure 5): Parquet metadata parsing grows linearly with
// the column count (52 ms at 10,000 columns) while Bullion's stays flat (1.2 ms at 10,000, always
// under 2 ms).
//
// Writes real Parquet files with 1,000 to 20,000 columns via hyparquet-writer and times locating
// one named column's byte range (a) through the Parquet footer parsed by hyparquet and (b) through
// our flat footer for the same file. Both readers are JavaScript, so language is not a factor.
//
// Usage: node run_exp2.mjs [--quick]
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { parquetMetadata, parquetReadObjects } from '../third_party/hyparquet/src/index.js'
import { parquetWriteFile } from '../third_party/hyparquet-writer/src/node.js'
import { writeFlatFooter, lookupFlat } from './flat_footer.mjs'

const here = path.dirname(fileURLToPath(import.meta.url))
const quick = process.argv.includes('--quick')
const RAW = path.join(here, '..', '..', 'Experimental_Results', 'raw')
const WORK = path.join(process.env.G33_SCRATCH || path.join(here, '..', '_scratch'), 'exp2')
fs.mkdirSync(WORK, { recursive: true })
fs.mkdirSync(RAW, { recursive: true })

const COLUMN_COUNTS = quick ? [1000, 2000] : [1000, 2000, 5000, 10000, 15000, 20000]
// Footer size scales with columns x row groups; Parquet writers store min/max statistics by default
const ROW_GROUPS = quick ? [1] : [1, 4]
const STATISTICS = [true, false]
const ROWS_PER_GROUP = 128
const WARMUP = quick ? 3 : 10
const RUNS = quick ? 7 : 41
const TYPE_CODE = { INT64: 1, FLOAT: 2, DOUBLE: 3, BYTE_ARRAY: 4 }

// Returns a seeded mulberry32 generator of floats in [0, 1)
function rng(seed) {
  return () => {
    seed |= 0; seed = seed + 0x6D2B79F5 | 0
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed)
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t
    return ((t ^ t >>> 14) >>> 0) / 4294967296
  }
}

// Generates n columns of the given row count: 80% INT64, 10% FLOAT, 5% DOUBLE, 5% strings, a simplified
// version of the type mix in Table 1 of the paper without nested list types
function makeColumns(n, rows, rand) {
  const cols = []
  for (let i = 0; i < n; i++) {
    const r = i % 20
    const name = `feature_${String(i).padStart(5, '0')}_${['clk_seq', 'imp_cnt', 'emb', 'ctx'][i % 4]}`
    if (r < 16) {
      const data = new BigInt64Array(rows)
      for (let k = 0; k < rows; k++) data[k] = BigInt(Math.floor(rand() * 1e9))
      cols.push({ name, data, type: 'INT64' })
    } else if (r < 18) {
      const data = new Float32Array(rows)
      for (let k = 0; k < rows; k++) data[k] = rand()
      cols.push({ name, data, type: 'FLOAT' })
    } else if (r < 19) {
      const data = new Float64Array(rows)
      for (let k = 0; k < rows; k++) data[k] = rand()
      cols.push({ name, data, type: 'DOUBLE' })
    } else {
      const data = []
      for (let k = 0; k < rows; k++) data.push('v' + Math.floor(rand() * 1000))
      cols.push({ name, data, type: 'STRING' })
    }
  }
  return cols
}

// Returns milliseconds elapsed since t0 (a hrtime bigint)
const ms = (t0) => Number(process.hrtime.bigint() - t0) / 1e6

// Locates a column the way a Parquet reader must: reads the footer, parses all of it, then looks the
// column up; returns the chunk ranges and the read, parse and lookup times
function parquetLocate(file, name) {
  const t0 = process.hrtime.bigint()
  const fd = fs.openSync(file, 'r')
  const size = fs.fstatSync(fd).size
  const tail = Buffer.alloc(8)
  fs.readSync(fd, tail, 0, 8, size - 8)
  const metaLen = tail.readUInt32LE(0)
  const footer = Buffer.alloc(metaLen + 8)
  fs.readSync(fd, footer, 0, metaLen + 8, size - 8 - metaLen)
  fs.closeSync(fd)
  const tRead = ms(t0)
  const t1 = process.hrtime.bigint()
  const meta = parquetMetadata(footer.buffer.slice(footer.byteOffset, footer.byteOffset + footer.byteLength))
  const tParse = ms(t1)
  const t2 = process.hrtime.bigint()
  // Skips the first schema entry, which is the root, not a column
  const idx = meta.schema.findIndex(s => s.name === name) - 1
  const chunks = meta.row_groups.map(rg => {
    const md = rg.columns[idx].meta_data
    const start = Number(md.dictionary_page_offset ?? md.data_page_offset)
    return { offset: start, size: Number(md.total_compressed_size), numValues: Number(md.num_values) }
  })
  const tLookup = ms(t2)
  return { chunks, index: idx, footerBytes: metaLen, tRead, tParse, tLookup, tTotal: ms(t0), meta }
}

// Locates a column through the flat footer: reads the footer bytes and searches them without parsing
function flatLocate(file, name) {
  const t0 = process.hrtime.bigint()
  const fd = fs.openSync(file, 'r')
  const size = fs.fstatSync(fd).size
  const tail = Buffer.alloc(12)
  fs.readSync(fd, tail, 0, 12, size - 12)
  const len = tail.readUInt32LE(0)
  const footer = Buffer.alloc(len)
  fs.readSync(fd, footer, 0, len, size - 12 - len)
  fs.closeSync(fd)
  const tRead = ms(t0)
  const t2 = process.hrtime.bigint()
  const hit = lookupFlat(footer, name)
  const tLookup = ms(t2)
  return { chunks: hit.chunks, index: hit.index, footerBytes: len, tRead, tParse: 0, tLookup, tTotal: ms(t0) }
}

// Writes one file per (statistics, row groups, columns) setting, checks both footers agree, then times them
const rows = []
for (const stats of STATISTICS) {
  for (const groups of ROW_GROUPS) {
    for (const n of COLUMN_COUNTS) {
      const rand = rng(33 + n)
      const file = path.join(WORK, `wide_${n}_${groups}_${stats ? 'stats' : 'nostats'}.parquet`)
      const columnData = makeColumns(n, ROWS_PER_GROUP * groups, rand)
      parquetWriteFile({ filename: file, columnData, statistics: stats, rowGroupSize: ROWS_PER_GROUP })

      // Builds the flat footer for the same file from its Parquet metadata
      const target = columnData[Math.floor(n * 0.618)].name
      const first = parquetLocate(file, target)
      const meta = first.meta
      const flatMeta = {
        numRows: Number(meta.num_rows),
        columns: meta.schema.slice(1).map(s => ({ name: s.name, type: TYPE_CODE[s.type] ?? 0 })),
        rowGroups: meta.row_groups.map(rg => rg.columns.map(c => ({
          offset: Number(c.meta_data.dictionary_page_offset ?? c.meta_data.data_page_offset),
          size: Number(c.meta_data.total_compressed_size),
          numValues: Number(c.meta_data.num_values),
        }))),
      }
      const flatFile = file.replace('.parquet', '.flatfooter')
      fs.writeFileSync(flatFile, writeFlatFooter(flatMeta))

      // Checks that the file reads back as valid Parquet and that both footers give the same answer
      if (meta.row_groups.length !== groups) throw new Error('unexpected row group count')
      const check = await parquetReadObjects({ file: fs.readFileSync(file).buffer, columns: [target], rowEnd: 3 })
      const src = columnData.find(c => c.name === target).data
      for (let k = 0; k < 3; k++) {
        if (String(check[k][target]) !== String(src[k])) throw new Error('Parquet read-back mismatch')
      }
      const flatFirst = flatLocate(flatFile, target)
      if (JSON.stringify(flatFirst.chunks) !== JSON.stringify(first.chunks) || flatFirst.index !== first.index) {
        throw new Error('flat footer and Parquet footer disagree')
      }

      // Times both lookups after a warm-up
      for (const [format, fn, f] of [['parquet', parquetLocate, file], ['flat', flatLocate, flatFile]]) {
        for (let i = 0; i < WARMUP; i++) fn(f, target)
        for (let run = 0; run < RUNS; run++) {
          const r = fn(f, target)
          rows.push({
            format, columns: n, row_groups: groups, statistics: stats, run,
            footer_bytes: r.footerBytes, file_bytes: fs.statSync(file).size,
            ms_read_footer: r.tRead.toFixed(4), ms_parse: r.tParse.toFixed(4),
            ms_lookup: r.tLookup.toFixed(4), ms_total: r.tTotal.toFixed(4),
          })
        }
      }
      // Returns the median of one timing column for the current setting
      const med = (fmt, key) => {
        const v = rows.filter(r => r.format === fmt && r.columns === n && r.row_groups === groups && r.statistics === stats)
          .map(r => Number(r[key])).sort((a, b) => a - b)
        return v[Math.floor(v.length / 2)]
      }
      console.log(`cols ${String(n).padStart(5)} rg ${groups} stats ${stats ? 'on ' : 'off'}: ` +
        `Parquet footer ${(first.footerBytes / 1e3).toFixed(0)} kB, total ${med('parquet', 'ms_total').toFixed(2)} ms ` +
        `(parse ${med('parquet', 'ms_parse').toFixed(2)}) | flat footer ${(flatFirst.footerBytes / 1e3).toFixed(0)} kB, ` +
        `total ${med('flat', 'ms_total').toFixed(3)} ms`)
      fs.rmSync(file); fs.rmSync(flatFile)
    }
  }
}

// Writes the raw CSV and the environment record
const suffix = quick ? '_quick' : ''
const header = Object.keys(rows[0])
fs.writeFileSync(path.join(RAW, `exp2_metadata_runs${suffix}.csv`),
  [header.join(','), ...rows.map(r => header.map(h => r[h]).join(','))].join('\n') + '\n')
fs.writeFileSync(path.join(RAW, `exp2_environment${suffix}.json`), JSON.stringify({
  node: process.version, platform: `${os.type()} ${os.release()}`, cpu: os.cpus()[0]?.model, cpu_count: os.cpus().length,
  rows_per_group: ROWS_PER_GROUP, warmup: WARMUP, runs: RUNS,
  hyparquet_commit: '8f4096afaa8da5d0bbd76a0225b44c71ac4fcd83',
  hyparquet_writer_commit: 'ea5f25cfcda7c295ed998ff6f01fdc5d870fce05',
  timestamp_utc: new Date().toISOString(),
}, null, 2))
console.log(`wrote exp2_metadata_runs${suffix}.csv (${rows.length} rows)`)
