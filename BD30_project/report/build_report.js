// Builds "BD-30 Review 1 Report.docx" in the same Amrita style as the literature review.
//   node build_report.js            (reads assets/summary.json + text/discussion.json + repo.json)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, Header, Footer,
  AlignmentType, WidthType, ShadingType, BorderStyle, PageNumber, LevelFormat, PageBreak,
  ExternalHyperlink, TabStopType, VerticalAlign, HeadingLevel,
} = require("docx");

const A = (f) => path.join(__dirname, "assets", f);
const S = JSON.parse(fs.readFileSync(A("summary.json"), "utf8"));
const T = JSON.parse(fs.readFileSync(path.join(__dirname, "text", "discussion.json"), "utf8"));
const REPO = JSON.parse(fs.readFileSync(path.join(__dirname, "repo.json"), "utf8"));
const R = Object.fromEntries(S.runs.map((r) => [r.run, r]));

const CRIM = "B5004B", PINK = "FBEAF0", GREY = "666666";
const BODY = "Times New Roman", HEAD = "Arial";
const PAGE_W = 11906, MARGIN = 1134, CW = PAGE_W - 2 * MARGIN; // A4, 2 cm margins

// ---------------------------------------------------------------- helpers
// inline markup: **bold**, *italic*
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 120, line: 300 }, ...opts });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const BUL = (text) => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(text),
  spacing: { after: 60, line: 288 } });
const NUM = (text, ref = "num") => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(text),
  spacing: { after: 60, line: 288 } });
const CAPTION = (text) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
  children: [new TextRun({ text, font: HEAD, size: 17, italics: true, color: GREY })] });

function img(file, widthPx, aspectFile) {
  const buf = fs.readFileSync(A(file));
  // PNG size from IHDR
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const width = widthPx, height = Math.round((widthPx * h) / w);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width, height } })] });
}

const border = { style: BorderStyle.SINGLE, size: 4, color: CRIM };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, i, isHead, shade) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: CRIM, type: ShadingType.CLEAR, color: "auto" }
      : shade ? { fill: PINK, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 }, verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({ alignment: (!isHead && opts.numeric && i > 0) ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: isHead ? [new TextRun({ text, bold: true, color: "FFFFFF", font: HEAD, size: 18 })]
        : runs(String(text), { font: HEAD, size: 18 }) })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false, ri % 2 === 1)) }))],
  });
}
const gap = () => new Paragraph({ spacing: { after: 80 }, children: [] });
const f2 = (x, d = 2) => (x === null || x === undefined ? "-" : Number(x).toFixed(d));
const mins = (s) => (s === null || s === undefined ? "not reached" : `${(s / 60).toFixed(1)} min`);

// ---------------------------------------------------------------- cover page
const logo = fs.readFileSync(A("amrita_logo.png"));
const bar = (pos) => new Paragraph({ border: { [pos]: { style: BorderStyle.SINGLE, size: 48, color: CRIM, space: 1 } }, children: [] });
const cover = [
  bar("top"),
  new Paragraph({ spacing: { before: 1300 }, alignment: AlignmentType.CENTER,
    children: [new ImageRun({ type: "png", data: logo, transformation: { width: 420, height: 122 } })] }),
  new Paragraph({ spacing: { before: 900, after: 200 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "BD-30 | REVIEW 1 REPORT", font: HEAD, bold: true, size: 26, color: CRIM })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0, line: 360 },
    children: [new TextRun({ text: "BigDL vs Spark TorchDistributor:", font: BODY, bold: true, size: 44 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240, line: 360 },
    children: [new TextRun({ text: "Data-Partition-Aware Distributed Deep Learning", font: BODY, bold: true, size: 44 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 18, color: CRIM, space: 1 } }, indent: { left: 3600, right: 3600 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 },
    children: [new TextRun({ text: "Subject: ", font: HEAD, size: 24 }), new TextRun({ text: "Big Data Analytics", font: HEAD, size: 24, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: "Submitted by", font: HEAD, bold: true, size: 20, color: GREY })] }),
];
const team = new Table({
  width: { size: 7400, type: WidthType.DXA }, columnWidths: [1000, 3400, 3000], alignment: AlignmentType.CENTER,
  rows: [["S.No", "Name", "Roll No"], ["1", "G. Gogulakrishnan", "CH.SC.U4AIE24019"], ["2", "HR Dhanush", "CH.SC.U4AIE24024"]]
    .map((r, ri) => new TableRow({ children: r.map((t, i) => new TableCell({
      borders: { top: border, bottom: border, left: border, right: border },
      width: { size: [1000, 3400, 3000][i], type: WidthType.DXA },
      shading: ri === 0 ? { fill: CRIM, type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 100, bottom: 100, left: 140, right: 140 },
      children: [new Paragraph({ children: [new TextRun({ text: t, font: HEAD, size: 19, bold: ri === 0, color: ri === 0 ? "FFFFFF" : "222222" })] })],
    })) })),
});
cover.push(team,
  new Paragraph({ spacing: { before: 1100 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Amrita Vishwa Vidyapeetham", font: HEAD, size: 21, color: GREY })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1000 },
    children: [new TextRun({ text: "December 2026", font: HEAD, size: 21, color: GREY })] }),
  bar("bottom"),
  new Paragraph({ children: [new PageBreak()] }));

// ---------------------------------------------------------------- body
const body = [];
const add = (...x) => body.push(...x);

// 1. Problem ID
add(H1("1. Problem ID"));
add(table(["Item", "Details"], [
  ["Problem ID", "**BD-30**"],
  ["Title", "BigDL vs Spark TorchDistributor: Data-Partition-Aware Distributed Deep Learning"],
  ["Review", "Review 1: implementation of the pipeline and first experimental results"],
  ["Base paper", "Elhmadany, Elmadah & Abdelmunim, *Instance Segmentation on Distributed Deep Learning Big Data Cluster*, Journal of Big Data, 11(1), Article 6, 2024"],
  ["DOI", "https://doi.org/10.1186/s40537-023-00871-9"],
  ["Workload", "Vision: instance segmentation (boxes and masks)"],
  ["Tools", "Apache Spark 3.5.10 and 3.1.3, BigDL Orca 2.4.0, PyTorch, Spark TorchDistributor"],
  ["Syllabus unit", "Unit 3"],
], [2400, CW - 2400]));
add(gap());
T.problem.forEach((p) => add(P(p)));

// 2. Methodology
add(H1("2. Methodology"));
add(P(T.method_intro));
add(img("methodology.png", 610));
add(CAPTION("Figure 1. Block diagram of the BD-30 Review 1 pipeline"));
add(H2("2.1 Description of the blocks"));
T.method_blocks.forEach((b) => add(BUL(b)));
add(H2("2.2 Partition-aware batching (proposed)"));
T.aware.forEach((p) => add(P(p)));
T.aware_steps.forEach((s) => add(NUM(s, "num_aware")));
add(H2("2.3 Fair-comparison protocol"));
T.fairness.forEach((b) => add(BUL(b)));

// 3. Dataset
add(H1("3. Dataset"));
add(H2("3.1 Dataset links"));
add(table(["Dataset", "Link", "Use in Review 1"], [
  ["COCO 2017 (images)", "https://cocodataset.org/#download", "Road-scene subset, used"],
  ["COCO 2017 annotations", "http://images.cocodataset.org/annotations/annotations_trainval2017.zip", "Instance masks and boxes"],
  ["Indian Driving Dataset (IDD)", "https://idd.insaan.iiit.ac.in/", "Planned for full-scale runs"],
], [2500, 4700, CW - 7200]));
add(gap());
add(H2("3.2 Dataset description"));
T.dataset.forEach((p) => add(P(p)));
add(table(["Class", "Train instances", "Val instances"], T.class_counts.map((r) => [r[0], String(r[1]), String(r[2])]),
  [3400, 3000, CW - 6400], { numeric: true }));
add(CAPTION("Table 1. Class distribution of the COCO road-scene subset (seed 30)"));
add(H2("3.3 Preprocessing"));
T.preprocessing.forEach((s) => add(NUM(s, "num_pre")));

// 4. Experimental setup
add(H1("4. Experimental Setup"));
add(H2("4.1 Hardware and software"));
add(table(["Component", "Specification"], T.hardware, [2600, CW - 2600]));
add(gap());
add(table(["Component", "TorchDistributor environment", "BigDL environment"], T.software, [2400, 3700, CW - 6100]));
add(CAPTION("Table 2. Hardware and software used for Review 1"));
add(H2("4.2 Training configuration"));
add(table(["Parameter", "Value"], T.hyper, [3400, CW - 3400]));
add(gap());
add(H2("4.3 Experiment matrix and metrics"));
add(table(["Run", "Framework", "Workers", "Partitioning"], S.runs.map((r) => [r.label, r.framework, String(r.workers), r.partition]),
  [3200, 3300, 1200, CW - 7700]));
add(CAPTION("Table 3. Configurations executed"));
T.metrics.forEach((b) => add(BUL(b)));

// 5. Results
add(H1("5. Results and Discussion"));
add(H2("5.1 Overall results"));
add(table(["Run", "img/s", "Speed-up", "Epoch (s)", "Box mAP", "Mask mAP", "Mask mAP50", "Time to target"],
  S.runs.map((r) => [r.label, f2(r.img_per_s), r.speedup ? `${f2(r.speedup)}x` : "-", f2(r.epoch_s, 0),
    f2(r.bbox_mAP, 3), f2(r.segm_mAP, 3), f2(r.segm_mAP50, 3), mins(r.time_to_target_s)]),
  [2300, 800, 950, 950, 900, 950, 1100, CW - 7950], { numeric: true }));
add(CAPTION(`Table 4. Results after ${S.runs[0] ? S.runs[0].epochs : 3} epochs on 1,000 training / 200 validation images. Target = mask mAP50 of ${f2(S.target_segm_mAP50, 3)} (90% of the baseline's final value)`));
T.results_overall.forEach((p) => add(P(p)));
add(H2("5.2 Throughput (RQ1)"));
add(img("fig_throughput.png", 560));
add(CAPTION("Figure 2. Training throughput by framework and worker count (same 8 CPU threads in every run)"));
T.results_throughput.forEach((p) => add(P(p)));
add(H2("5.3 Accuracy and time-to-accuracy (RQ1)"));
add(img("fig_time_to_accuracy.png", 560));
add(CAPTION("Figure 3. Mask mAP@0.5 against cumulative training time (4-worker runs and baseline)"));
T.results_accuracy.forEach((p) => add(P(p)));
add(H2("5.4 Data movement (RQ2)"));
add(table(["Run", "Loopback traffic per epoch", "Per training image", "Data-loading share of step time"],
  S.runs.filter((r) => r.workers > 1).map((r) => [r.label, r.loopback_MB_per_epoch ? `${f2(r.loopback_MB_per_epoch / 1000, 2)} GB` : "-",
    r.loopback_MB_per_img ? `${f2(r.loopback_MB_per_img, 2)} MB` : "-", r.data_time_frac !== null ? `${f2(r.data_time_frac * 100, 1)} %` : "not exposed"]),
  [3300, 2200, 1900, CW - 7400], { numeric: true }));
add(CAPTION("Table 5. Communication volume measured on the loopback interface"));
T.results_movement.forEach((p) => add(P(p)));
add(H2("5.5 Partitioning: imbalance and skew (RQ3, RQ4 preview)"));
add(img("fig_partitions.png", 560));
add(CAPTION("Figure 4. Default vs partition-aware assignment of the 1,000 training images"));
T.results_partition.forEach((p) => add(P(p)));

// 6. Limitations
add(H1("6. Limitations"));
T.limitations.forEach((b) => add(BUL(b)));

// 7. Conclusion
add(H1("7. Conclusion"));
T.conclusion.forEach((p) => add(P(p)));
add(H2("7.1 Plan for Review 2"));
T.next.forEach((b) => add(BUL(b)));

// 8. GitHub
add(H1("8. GitHub Repository"));
add(table(["Item", "Details"], [
  ["Repository", REPO.url],
  ["Branch", REPO.branch],
  ["Committed version", REPO.commit],
  ["Commit link", REPO.commit_url],
  ["Contents", "Environment setup scripts, data download script, training code for both frameworks, partition analysis, raw result JSON files, report sources"],
], [2400, CW - 2400]));
add(gap());
add(P(T.repo_note));

// References
add(H1("References"));
T.references.forEach((r) => add(new Paragraph({ children: runs(r), indent: { left: 567, hanging: 567 },
  spacing: { after: 100, line: 276 }, alignment: AlignmentType.LEFT })));

// ---------------------------------------------------------------- document
const header = new Header({ children: [new Paragraph({
  border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: CRIM, space: 4 } },
  tabStops: [{ type: TabStopType.RIGHT, position: CW }],
  children: [new ImageRun({ type: "png", data: logo, transformation: { width: 120, height: 35 } }),
    new TextRun({ text: "\tBD-30 Review 1 Report  |  Big Data Analytics", font: HEAD, size: 16, color: GREY })],
})] });
const footer = new Footer({ children: [new Paragraph({
  border: { top: { style: BorderStyle.SINGLE, size: 4, color: "DDDDDD", space: 4 } },
  tabStops: [{ type: TabStopType.RIGHT, position: CW }],
  children: [new TextRun({ text: "BigDL vs Spark TorchDistributor", font: HEAD, size: 16, color: GREY }),
    new TextRun({ children: ["\tPage ", PageNumber.CURRENT], font: HEAD, size: 16, color: GREY })],
})] });

const numCfg = (ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
  alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] });
const doc = new Document({
  creator: "G. Gogulakrishnan, HR Dhanush", title: "BD-30 Review 1 Report",
  styles: {
    default: { document: { run: { font: BODY, size: 23 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: HEAD, size: 32, bold: true, color: CRIM }, paragraph: { spacing: { before: 300, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: HEAD, size: 24, bold: true, color: "222222" }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 567, hanging: 284 } }, run: { color: CRIM } } }] },
    numCfg("num"), numCfg("num_aware"), numCfg("num_pre")] },
  sections: [
    { properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: 567, bottom: 567, left: MARGIN, right: MARGIN } } },
      children: cover },
    { properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: 1300, bottom: 1134, left: MARGIN, right: MARGIN, header: 500, footer: 500 },
        pageNumbers: { start: 2 } } },
      headers: { default: header }, footers: { default: footer }, children: body },
  ],
});
const out = path.join(__dirname, "..", "..", "BD-30 Review 1 Report.docx");
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("Saved", out); });
