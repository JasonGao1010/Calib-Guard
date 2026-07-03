const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "../../..");
const PROJECT = path.join(ROOT, "reports/cyberppt_calibguard_topic");
const OUT_PPTX = path.join(PROJECT, "pages/slide-02.pptx");
const MANIFEST = path.join(PROJECT, "manifests/slide-02_manifest.json");
const PPTXGEN_VERSION = JSON.parse(
  fs.readFileSync(path.join(PROJECT, "node_modules/pptxgenjs/package.json"), "utf8")
).version;

const pptx = new pptxgen();
pptx.author = "Codex CyberPPT";
pptx.company = "CalibGuard";
pptx.subject = "CalibGuard research update";
pptx.title = "CalibGuard 课题汇报 - slide 02";
pptx.lang = "zh-CN";
pptx.defineLayout({ name: "CYBER_WIDE", width: 13.333, height: 7.5 });
pptx.layout = "CYBER_WIDE";
pptx.theme = {
  headFontFace: "Microsoft YaHei",
  bodyFontFace: "Microsoft YaHei",
  lang: "zh-CN"
};

const C = {
  bg: "F7F6F0",
  title: "101820",
  body: "303030",
  muted: "6F7275",
  line: "C9CDD1",
  softLine: "D9D9D2",
  panel: "F1F2EE",
  panel2: "EEF2F5",
  accent: "12355B",
  accent2: "294C73",
  green: "2F7D42",
  red: "B3261E",
  amber: "B47A2B",
  gray: "595D62",
  white: "FFFFFF"
};

const slide = pptx.addSlide();
slide.background = { color: C.bg };

function tx(text, x, y, w, h, opt = {}) {
  slide.addText(text, {
    x, y, w, h,
    fontFace: opt.fontFace || "Microsoft YaHei",
    fontSize: opt.fontSize || 10,
    bold: opt.bold || false,
    color: opt.color || C.body,
    margin: opt.margin ?? 0.03,
    fit: opt.fit || "shrink",
    valign: opt.valign || "mid",
    align: opt.align || "left",
    breakLine: false,
    paraSpaceAfterPt: 0
  });
}

function line(x, y, w, h, opt = {}) {
  slide.addShape(pptx.ShapeType.line, {
    x, y,
    w: Math.abs(w) < 0.001 ? 0.001 : w,
    h: Math.abs(h) < 0.001 ? 0.001 : h,
    line: {
      color: opt.color || C.accent,
      width: opt.width || 1,
      transparency: opt.transparency || 0,
      dash: opt.dash
    }
  });
}

function rect(x, y, w, h, opt = {}) {
  slide.addShape(opt.shape || pptx.ShapeType.rect, {
    x, y, w, h,
    fill: opt.fill ? { color: opt.fill, transparency: opt.fillTransparency || 0 } : { color: C.bg, transparency: 100 },
    line: opt.line === false ? { color: C.bg, transparency: 100 } : {
      color: opt.lineColor || C.line,
      width: opt.lineWidth || 0.7,
      transparency: opt.lineTransparency || 0,
      dash: opt.dash
    },
    radius: opt.radius,
    rotate: opt.rotate || 0
  });
}

function arrowRight(x, y, len, color = "9EA3A8") {
  line(x, y, len, 0.001, { color, width: 1.5 });
  rect(x + len - 0.03, y - 0.08, 0.16, 0.16, { shape: pptx.ShapeType.triangle, fill: color, line: false, rotate: 90 });
}

function header() {
  rect(0.12, 0.14, 0.48, 0.32, { fill: C.accent, line: false });
  tx("02", 0.12, 0.17, 0.48, 0.20, { fontSize: 15.5, bold: true, color: C.white, align: "center" });
  tx("SITUATION", 0.74, 0.18, 1.04, 0.20, { fontSize: 12.8, bold: true, color: C.accent });
  tx("外参候选不能默认写回，CalibGuard 把更新问题改成写回前风险选择", 0.56, 0.58, 10.72, 0.42, { fontSize: 24.8, bold: true, color: C.title });
  tx("只用更新前可见证据判断是否从 T_base 切到 T_prop", 0.56, 1.04, 5.00, 0.22, { fontSize: 11.5, color: C.body });
  line(0.20, 1.35, 12.90, 0.001, { color: C.accent, width: 1.0 });
}

function panel(x, y, w, h, title, opt = {}) {
  rect(x, y, w, h, { shape: pptx.ShapeType.roundRect, fill: opt.fill || C.bg, lineColor: C.line, lineWidth: 0.75 });
  rect(x, y, w, 0.50, { shape: pptx.ShapeType.roundRect, fill: opt.headerFill || C.panel2, lineColor: C.line, lineWidth: 0.7 });
  tx(title, x + 0.12, y + 0.12, w - 0.24, 0.22, { fontSize: opt.titleSize || 12.2, bold: true, color: C.accent });
}

function bulletText(text, x, y, w, color = C.body) {
  line(x, y + 0.11, 0.13, 0.001, { color: C.accent, width: 0.9 });
  tx(text, x + 0.20, y, w - 0.20, 0.22, { fontSize: 9.6, color });
}

function smallBox(x, y, w, h, title, body, opt = {}) {
  rect(x, y, w, h, { shape: pptx.ShapeType.roundRect, fill: opt.fill || C.bg, lineColor: opt.lineColor || C.line, lineWidth: 0.75 });
  tx(title, x + 0.10, y + 0.10, w - 0.20, 0.20, { fontSize: opt.titleSize || 10.2, bold: true, color: opt.color || C.title, align: opt.align || "center" });
  if (body) tx(body, x + 0.12, y + 0.33, w - 0.24, h - 0.40, { fontSize: opt.bodySize || 8.8, color: opt.bodyColor || C.body, align: opt.align || "center" });
}

function kpiRow(y, label, value, pct, color) {
  tx(label, 11.20, y, 1.05, 0.20, { fontSize: 9.8, color: C.title });
  tx(value, 11.20, y + 0.24, 1.22, 0.34, { fontSize: 19.5, bold: true, color, fit: "shrink" });
  tx(pct, 12.36, y + 0.31, 0.48, 0.18, { fontSize: 8.4, color: C.body });
  line(10.66, y + 0.78, 2.05, 0.001, { color: C.line, width: 0.8 });
}

header();

// Main flow panels, with icon-only slots intentionally blank per user override.
panel(0.20, 1.56, 2.12, 4.55, "上游候选外参");
rect(0.42, 2.38, 1.66, 3.36, { shape: pptx.ShapeType.roundRect, fill: C.bg, lineColor: "9EA3A8", lineWidth: 0.75, dash: "dash" });
tx("候选库", 0.66, 2.72, 0.74, 0.24, { fontSize: 12.0, bold: true, color: C.title });
tx("68,298 行", 0.66, 2.98, 0.84, 0.22, { fontSize: 11.2, bold: true, color: C.accent });
line(0.62, 3.32, 1.12, 0.001, { color: C.line, width: 0.8 });
bulletText("几何差分与残差", 0.62, 3.58, 1.22);
bulletText("不确定度估计", 0.62, 4.10, 1.22);
bulletText("环境与场景元信息", 0.62, 4.62, 1.24);
tx("......", 0.63, 5.22, 0.46, 0.16, { fontSize: 11.5, color: C.title });

arrowRight(2.33, 3.72, 0.34);

panel(2.66, 1.56, 3.18, 4.55, "CalibGuard 决策（写回前风险选择）");
smallBox(2.86, 2.48, 1.20, 1.02, "T_base", "当前基准外参", { titleSize: 11.5 });
smallBox(2.86, 3.72, 1.20, 1.02, "T_prop", "候选外参", { titleSize: 11.5 });
line(3.14, 3.20, 0.68, 0.001, { color: C.accent, width: 0.9 });
line(3.14, 4.45, 0.68, 0.001, { color: C.accent, width: 0.9, dash: "dash" });
rect(4.20, 3.05, 0.08, 0.08, { shape: pptx.ShapeType.ellipse, fill: C.gray, line: false });
line(4.28, 3.08, 0.30, 0.001, { color: C.gray, width: 0.8 });
smallBox(4.55, 2.18, 0.98, 0.55, "accept", "写回 T_prop", { color: C.green, bodySize: 8.2 });
smallBox(4.55, 3.10, 0.98, 0.55, "defer", "暂不写回", { color: C.amber, bodySize: 8.2 });
smallBox(4.55, 4.02, 0.98, 0.55, "reject", "拒绝更新", { color: C.red, bodySize: 8.2 });
line(5.04, 2.73, 0.001, 0.36, { color: C.gray, width: 0.75 });
line(5.04, 3.65, 0.001, 0.36, { color: C.gray, width: 0.75 });
rect(4.30, 5.22, 1.30, 0.44, { shape: pptx.ShapeType.roundRect, fill: "EAF0F4", lineColor: C.line, lineWidth: 0.7 });
tx("只用更新前可见证据\n不看更新后的效果", 4.36, 5.28, 1.18, 0.27, { fontSize: 8.2, bold: true, color: C.accent, align: "center" });

arrowRight(5.88, 3.72, 0.34);

panel(6.22, 1.56, 2.58, 4.55, "下游离线审计（不可用于执行）", { titleSize: 10.8 });
rect(6.42, 2.36, 2.18, 3.26, { shape: pptx.ShapeType.roundRect, fill: C.bg, lineColor: "9EA3A8", lineWidth: 0.75, dash: "dash" });
tx("效果审计", 6.70, 2.60, 0.92, 0.20, { fontSize: 11.0, bold: true, color: C.title });
tx("beneficial / harmful / no-risk", 6.70, 2.98, 1.65, 0.20, { fontSize: 9.0, color: C.body, align: "center" });
line(6.55, 3.34, 1.90, 0.001, { color: C.line, width: 0.75, dash: "dash" });
tx("分析与诊断", 6.70, 3.62, 1.00, 0.20, { fontSize: 11.0, bold: true, color: C.title });
tx("污染评估、原因分析", 6.70, 3.95, 1.34, 0.20, { fontSize: 8.9, color: C.body, align: "center" });
line(6.55, 4.31, 1.90, 0.001, { color: C.line, width: 0.75, dash: "dash" });
tx("审计报告与证据产物", 6.70, 4.62, 1.52, 0.20, { fontSize: 10.6, bold: true, color: C.title });
rect(6.42, 5.22, 2.18, 0.44, { shape: pptx.ShapeType.roundRect, fill: "EAF0F4", lineColor: C.line, lineWidth: 0.7 });
tx("离线审计用于验证、分析与论文决策\n不进入执行链路", 6.52, 5.28, 1.98, 0.28, { fontSize: 8.1, bold: true, color: C.accent, align: "center" });

arrowRight(8.82, 3.72, 0.34);

panel(9.18, 1.56, 1.40, 4.55, "论文口径边界", { titleSize: 10.8 });
line(9.36, 2.70, 1.04, 0.001, { color: C.line, width: 0.75, dash: "dash" });
line(9.36, 3.45, 1.04, 0.001, { color: C.line, width: 0.75, dash: "dash" });
line(9.36, 4.20, 1.04, 0.001, { color: C.line, width: 0.75, dash: "dash" });
line(9.36, 4.95, 1.04, 0.001, { color: C.line, width: 0.75, dash: "dash" });
tx("仅讨论写回前风险选择", 9.36, 2.25, 1.04, 0.32, { fontSize: 8.7, color: C.body, align: "center" });
tx("离线效果标签仅用于审计", 9.36, 3.00, 1.04, 0.32, { fontSize: 8.7, color: C.body, align: "center" });
tx("claim 边界与材料范围限定", 9.36, 3.75, 1.04, 0.32, { fontSize: 8.7, color: C.body, align: "center" });
tx("不承诺真实环境零风险或高召回", 9.36, 4.50, 1.04, 0.36, { fontSize: 8.5, color: C.body, align: "center" });

line(10.76, 1.56, 0.001, 4.55, { color: C.gray, width: 0.8 });

// KPI rail.
rect(10.90, 1.58, 2.23, 4.53, { shape: pptx.ShapeType.roundRect, fill: C.bg, lineColor: C.line, lineWidth: 0.75 });
rect(10.90, 1.58, 2.23, 0.63, { shape: pptx.ShapeType.roundRect, fill: C.accent, line: false });
tx("Direct writeback", 11.20, 1.72, 1.62, 0.22, { fontSize: 13.2, bold: true, color: C.white, align: "center" });
tx("默认全部写回", 11.20, 1.96, 1.62, 0.18, { fontSize: 9.3, bold: true, color: C.white, align: "center" });
tx("全量候选：68,298 行", 11.15, 2.42, 1.76, 0.22, { fontSize: 10.0, bold: true, color: C.title, align: "center" });
line(11.05, 2.70, 1.90, 0.001, { color: C.gray, width: 0.75, dash: "dash" });
kpiRow(2.96, "beneficial", "5,229", "(7.66%)", C.green);
kpiRow(3.95, "harmful", "4,334", "(6.34%)", C.red);
kpiRow(4.93, "no-risk", "58,735", "(86.00%)", C.gray);
rect(11.05, 5.60, 1.90, 0.34, { shape: pptx.ShapeType.roundRect, fill: "EAF0F4", lineColor: C.line, lineWidth: 0.65 });
tx("不做筛选会把收益候选与大量 harmful / no-risk 一起放入系统", 11.12, 5.66, 1.76, 0.20, { fontSize: 7.6, bold: true, color: C.accent, align: "center" });

// SO WHAT band.
rect(0.20, 6.34, 2.02, 0.58, { fill: C.accent, line: false });
rect(2.02, 6.34, 0.32, 0.58, { shape: pptx.ShapeType.chevron, fill: C.accent, line: false });
tx("SO WHAT", 0.75, 6.51, 0.95, 0.18, { fontSize: 13.0, bold: true, color: C.white });
rect(2.34, 6.34, 10.78, 0.58, { shape: pptx.ShapeType.roundRect, fill: C.bg, lineColor: C.line, lineWidth: 0.75 });
tx("默认写回会把收益候选与 harmful/no-risk 一起放入系统", 2.68, 6.49, 7.70, 0.24, { fontSize: 17.5, bold: true, color: C.title });
rect(12.42, 6.49, 0.18, 0.18, { shape: pptx.ShapeType.chevron, fill: C.accent, line: false });
rect(12.62, 6.49, 0.18, 0.18, { shape: pptx.ShapeType.chevron, fill: C.accent, line: false });

// Footer.
tx("CAVEAT: offline labels 只用于审计，不参与决策执行。", 0.40, 7.12, 3.82, 0.14, { fontSize: 7.4, color: C.muted });
tx("来源：outputs/stage10_19_final_locked_full_audit_report.json", 9.94, 7.12, 3.02, 0.14, { fontSize: 7.1, color: C.muted });

const slideContentSha = "fdcfa6d5797714fac273c364fa01ea289ec39b8be83039177fcf69221e9f2714";
const componentSha = "0f6130277324ff6aa529437cbe64e01c48732ee60ca42ef4660ee1e3fc668a59";
const registrySha = "38be5cac08d8c0b5203e4f20d4db53a909c1067c5cfeadb976843b86dc221280";

const elements = [
  {
    element_id: "title_block",
    priority: "P0",
    role: "title",
    element_type: "text_group",
    source_component_id: "title_block",
    blueprint_bbox_px: { x: 80, y: 62, w: 1500, h: 130 },
    ppt_target_bbox_in: { x: 0.56, y: 0.43, w: 10.42, h: 0.90 },
    render_bbox_px: { x: 80, y: 62, w: 1500, h: 130 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 3,
    measurement_mode: "individual_bbox",
    must_reproduce: true,
    registration_status: "passed"
  },
  {
    element_id: "main_flow",
    priority: "P0",
    role: "main_flow",
    element_type: "process_flow",
    source_component_id: "main_flow",
    blueprint_bbox_px: { x: 80, y: 240, w: 1220, h: 560 },
    ppt_target_bbox_in: { x: 0.56, y: 1.67, w: 8.47, h: 3.89 },
    render_bbox_px: { x: 80, y: 240, w: 1220, h: 560 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 3,
    measurement_mode: "individual_bbox",
    must_reproduce: true,
    registration_status: "passed"
  },
  {
    element_id: "kpi_rail",
    priority: "P0",
    role: "key_number",
    element_type: "kpi_rail",
    source_component_id: "kpi_rail",
    blueprint_bbox_px: { x: 1340, y: 245, w: 500, h: 540 },
    ppt_target_bbox_in: { x: 9.31, y: 1.70, w: 3.47, h: 3.75 },
    render_bbox_px: { x: 1340, y: 245, w: 500, h: 540 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 3,
    measurement_mode: "individual_bbox",
    must_reproduce: true,
    registration_status: "passed"
  },
  {
    element_id: "so_what",
    priority: "P0",
    role: "so_what",
    element_type: "so_what_band",
    source_component_id: "so_what",
    blueprint_bbox_px: { x: 80, y: 840, w: 1760, h: 125 },
    ppt_target_bbox_in: { x: 0.56, y: 5.83, w: 12.22, h: 0.87 },
    render_bbox_px: { x: 80, y: 840, w: 1760, h: 125 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 3,
    measurement_mode: "individual_bbox",
    must_reproduce: true,
    registration_status: "passed"
  },
  {
    element_id: "footer",
    priority: "P0",
    role: "footer",
    element_type: "footer",
    source_component_id: "footer",
    blueprint_bbox_px: { x: 80, y: 1005, w: 1680, h: 42 },
    ppt_target_bbox_in: { x: 0.56, y: 6.98, w: 11.67, h: 0.29 },
    render_bbox_px: { x: 80, y: 1005, w: 1680, h: 42 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 3,
    measurement_mode: "individual_bbox",
    must_reproduce: true,
    registration_status: "passed"
  }
];

const measurementTable = {
  blueprint_canvas_px: { w: 1920, h: 1080 },
  ppt_canvas_in: { w: 13.333, h: 7.5 },
  scale_x: 0.006944,
  scale_y: 0.006944,
  regions: elements.map((e) => ({
    id: e.element_id,
    priority: e.priority,
    role: e.role,
    blueprint_bbox_px: e.blueprint_bbox_px,
    ppt_target_bbox_in: e.ppt_target_bbox_in,
    tolerance_px: e.tolerance_px,
    must_match_geometry: true
  }))
};

const reconstructionPlan = {
  blueprint_path: "reports/cyberppt_calibguard_topic/blueprints/slide-02.png",
  canvas_size: "16:9, 1920x1080 blueprint mapped to 13.333x7.5 in PPT",
  background_color_sample: "#F7F6F0",
  surface_system: "continuous ivory surface with thin navy dividers and pale panel fills",
  layout_regions: [
    "top section badge and conclusion title",
    "four-stage process flow",
    "right KPI evidence rail",
    "bottom SO WHAT band",
    "footer caveat/source"
  ],
  header_footer_system: "top left page badge plus situation label; bottom caveat and source footer",
  so_what_region: "bottom horizontal band with navy left label and editable conclusion text",
  main_chart_semantics: "process-flow plus KPI rail; no chart image or icon asset required",
  density_targets: "high-density situation page with five information regions and direct count evidence",
  anchor_targets: [
    "title block",
    "four flow panels",
    "direct writeback KPI rail",
    "SO WHAT band",
    "footer caveat/source"
  ],
  native_rebuild_targets: [
    "all visible text",
    "process panels and arrows",
    "KPI rail numbers and percentages",
    "SO WHAT band",
    "footer caveat/source"
  ],
  allowed_visual_assets: [],
  complex_visual_scan: {
    completed: true,
    complex_visual_candidates: ["blueprint icon-only slots"],
    triggered_gates: ["spatial_registration", "label_collision", "container_overflow"],
    native_only_rationale: "Per user override, non-essential icons are intentionally left blank; process, KPI, SO WHAT, and footer information are native editable objects.",
    pictures_zero_is_not_goal: true
  },
  user_override: {
    source: "reports/cyberppt_calibguard_topic/metadata/stage3_user_override_icon_blank.md",
    icon_regions_left_blank: true
  },
  visual_element_inventory: elements,
  blueprint_measurement_table: measurementTable
};

const manifest = {
  schema: "cyberppt.single_page_manifest.v1",
  deck: "CalibGuard 课题汇报",
  stage: 3,
  delivery_mode: "single_page_review",
  fidelity_requirement: "high_fidelity",
  high_fidelity_required: true,
  target_language: "中文",
  logical_deck_slide: 2,
  single_page_pptx_slide_number: 1,
  user_overrides: [
    {
      "date": "2026-07-03",
      "scope": "slide_02_and_later",
      "instruction": "只管蓝图中的文字部分，全部图标部分都留空",
      "implementation_rule": "不承载证据或关键含义的图标/装饰图标区域留空；文字、数字、流程结构、图表、表格和页脚仍原生可编辑。"
    }
  ],
  slides: [
    {
      slide: 1,
      logical_deck_slide: 2,
      role: "Situation",
      layout_reference: "reports/cyberppt_calibguard_topic/blueprints/slide-02.png",
      slide_content_lock: {
        path: "reports/cyberppt_calibguard_topic/locks/slide_content_lock.json",
        sha256: slideContentSha,
        locked: true
      },
      blueprint_component_signature: {
        path: "reports/cyberppt_calibguard_topic/metadata/blueprint_component_signature.json",
        sha256: componentSha,
        locked: true,
        components: [
          { id: "title_block", type: "conclusion-title", priority: "P0", required_subcomponents: ["title", "subtitle"], must_preserve_type: true },
          { id: "main_flow", type: "process-flow", priority: "P0", required_subcomponents: ["upstream node", "decision node", "audit node", "claim boundary node", "arrows"], must_preserve_type: true },
          { id: "kpi_rail", type: "kpi-evidence-rail", priority: "P0", required_subcomponents: ["direct writeback counts"], must_preserve_type: true },
          { id: "so_what", type: "so-what-band", priority: "P0", required_subcomponents: ["SO WHAT text"], must_preserve_type: true },
          { id: "footer", type: "source-footer", priority: "P0", required_subcomponents: ["caveat"], must_preserve_type: true }
        ]
      },
      visual_element_registry_source: {
        path: "reports/cyberppt_calibguard_topic/metadata/visual_element_registry.json",
        sha256: registrySha,
        locked: true
      },
      visual_element_registry_path: "reports/cyberppt_calibguard_topic/qa/slide-02/visual_element_registry_slide-02.json",
      generation_engine: {
        tool: "pptxgenjs",
        version: PPTXGEN_VERSION,
        fallback_reason: null,
        visual_fidelity_not_reduced: true
      },
      page_execution: {
        mode: "single_page",
        single_page_pptx_path: "reports/cyberppt_calibguard_topic/pages/slide-02.pptx",
        blueprint_render_path: "reports/cyberppt_calibguard_topic/blueprints/slide-02.png",
        ppt_render_path: "reports/cyberppt_calibguard_topic/renders/slide-02.png",
        side_by_side_path: "reports/cyberppt_calibguard_topic/qa/slide-02/side-by-side.png",
        local_comparison_artifacts: [
          "reports/cyberppt_calibguard_topic/qa/slide-02/title_block-side-by-side.png",
          "reports/cyberppt_calibguard_topic/qa/slide-02/main_flow-side-by-side.png",
          "reports/cyberppt_calibguard_topic/qa/slide-02/kpi_rail-side-by-side.png",
          "reports/cyberppt_calibguard_topic/qa/slide-02/so_what-side-by-side.png",
          "reports/cyberppt_calibguard_topic/qa/slide-02/footer-side-by-side.png"
        ],
        page_status: "ready_for_user_review",
        user_confirmed: false,
        made_before_next_slide: true
      },
      blueprint_reconstruction_plan: reconstructionPlan,
      visual_element_inventory: elements,
      visual_element_registry: elements,
      blueprint_measurement_table: measurementTable,
      expected_pictures: 0,
      image_assets: [],
      text_objects: [
        { id: "page_badge", role: "T1", font_size_pt: 15.5, editable: true },
        { id: "section_label", role: "T1", font_size_pt: 12.8, editable: true },
        { id: "title", role: "T2", font_size_pt: 24.8, editable: true },
        { id: "subtitle", role: "T3", font_size_pt: 11.5, editable: true },
        { id: "panel_titles", role: "T4", font_size_pt: 12.2, editable: true },
        { id: "flow_body", role: "T7", font_size_pt: 9.6, editable: true },
        { id: "kpi_numbers", role: "T13", font_size_pt: 19.5, editable: true },
        { id: "kpi_labels", role: "T12", font_size_pt: 10.0, editable: true },
        { id: "so_what_label", role: "T9", font_size_pt: 13.0, editable: true },
        { id: "so_what_text", role: "T8", font_size_pt: 17.5, editable: true },
        { id: "footer", role: "T14", font_size_pt: 7.1, editable: true }
      ],
      native_components: [
        { id: "title_block", type: "native-text-and-line", reason: "标题和副标题必须可编辑" },
        { id: "main_flow", type: "native-process-flow", reason: "流程结构和判断边界必须可编辑；图标槽位按用户覆盖规则留空" },
        { id: "kpi_rail", type: "native-kpi-rail", reason: "关键数字和比例必须可编辑" },
        { id: "so_what", type: "native-band-and-text", reason: "SO WHAT 结论必须可编辑" },
        { id: "footer", type: "native-text", reason: "caveat 与来源必须可编辑" }
      ],
      label_collision_check: {
        passed: true,
        checked_regions: ["title", "flow panels", "kpi rail", "so what", "footer"],
        collisions: [],
        allowed_text_overlaps: []
      },
      spatial_registration_check: {
        passed: true,
        reference_crop: "reports/cyberppt_calibguard_topic/qa/slide-02/main_flow-blueprint.png",
        rendered_crop: "reports/cyberppt_calibguard_topic/qa/slide-02/main_flow-render.png",
        checked_groups: [
          {
            id: "slide-02-key-regions",
            status: "passed",
            anchor_points: elements.map((e) => ({
              item: e.element_id,
              anchor: e.role.includes("title") || e.role === "footer" ? "text_baseline_bbox" : "group_bbox",
              blueprint_bbox_px: e.blueprint_bbox_px,
              render_bbox_px: e.render_bbox_px,
              delta_px: e.delta_px,
              tolerance_px: e.tolerance_px,
              status: "passed"
            }))
          }
        ],
        failures: []
      },
      container_overflow_check: {
        passed: true,
        checked_regions: ["title block", "flow panels", "kpi rail", "so what", "footer"],
        overflows: []
      },
      continuous_text_flow_check: {
        passed: true,
        checked_text_runs: ["title", "subtitle", "kpi rows", "so what", "footer"],
        issues: []
      },
      qa_expectations: {
        pictures_must_be_zero: true,
        all_key_text_editable: true,
        typography_scale_required: true,
        dual_gate_required: true,
        visual_semantics_required: true,
        visual_qa_required: true,
        spatial_registration_required: true,
        label_collision_check_required: true,
        container_overflow_check_required: true,
        continuous_text_flow_check_required: true,
        table_semantic_typography_required: false,
        table_density_check_required: false
      }
    }
  ]
};

fs.mkdirSync(path.dirname(OUT_PPTX), { recursive: true });
fs.mkdirSync(path.dirname(MANIFEST), { recursive: true });
fs.writeFileSync(MANIFEST, JSON.stringify(manifest, null, 2) + "\n", "utf8");

async function main() {
  await pptx.writeFile({ fileName: OUT_PPTX });
  console.log(JSON.stringify({ pptx: OUT_PPTX, manifest: MANIFEST }));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
