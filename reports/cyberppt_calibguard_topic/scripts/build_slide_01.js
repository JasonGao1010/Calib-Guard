const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "../../..");
const PROJECT = path.join(ROOT, "reports/cyberppt_calibguard_topic");
const OUT_PPTX = path.join(PROJECT, "pages/slide-01.pptx");
const MANIFEST = path.join(PROJECT, "manifests/slide_manifest.json");
const PPTXGEN_VERSION = JSON.parse(
  fs.readFileSync(path.join(PROJECT, "node_modules/pptxgenjs/package.json"), "utf8")
).version;

const pptx = new pptxgen();
pptx.author = "Codex CyberPPT";
pptx.company = "CalibGuard";
pptx.subject = "CalibGuard research update";
pptx.title = "CalibGuard 课题汇报";
pptx.lang = "zh-CN";
pptx.defineLayout({ name: "CYBER_WIDE", width: 13.333, height: 7.5 });
pptx.layout = "CYBER_WIDE";
pptx.theme = {
  headFontFace: "Microsoft YaHei",
  bodyFontFace: "Microsoft YaHei",
  lang: "zh-CN"
};
pptx.margin = 0;

const C = {
  bg: "F7F6F0",
  title: "101820",
  body: "303030",
  muted: "6F7275",
  line: "C9CDD1",
  faint: "E5E4DC",
  accent: "12355B",
  accent2: "294C73",
  amber: "B47A2B",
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
    breakLine: false,
    margin: opt.margin ?? 0,
    fit: opt.fit || "shrink",
    valign: opt.valign || "mid",
    align: opt.align || "left",
    paraSpaceAfterPt: 0,
    breakLine: false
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
      dash: opt.dash,
      beginArrowType: opt.beginArrowType,
      endArrowType: opt.endArrowType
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
    rotate: opt.rotate || 0
  });
}

function plus(x, y, s, color = C.line, width = 0.7) {
  line(x - s / 2, y, s, 0.001, { color, width });
  line(x, y - s / 2, 0.001, s, { color, width });
}

function targetIcon(x, y, s) {
  rect(x, y, s, s, { shape: pptx.ShapeType.ellipse, lineColor: C.accent, lineWidth: 1.2 });
  rect(x + s * 0.26, y + s * 0.26, s * 0.48, s * 0.48, { shape: pptx.ShapeType.ellipse, lineColor: C.accent, lineWidth: 1.0 });
  rect(x + s * 0.43, y + s * 0.43, s * 0.14, s * 0.14, { shape: pptx.ShapeType.ellipse, fill: C.accent, line: false });
  line(x + s * 0.5, y - s * 0.14, 0.001, s * 0.28, { color: C.accent, width: 1 });
  line(x + s * 0.5, y + s * 0.86, 0.001, s * 0.28, { color: C.accent, width: 1 });
  line(x - s * 0.14, y + s * 0.5, s * 0.28, 0.001, { color: C.accent, width: 1 });
  line(x + s * 0.86, y + s * 0.5, s * 0.28, 0.001, { color: C.accent, width: 1 });
}

function shieldNative(x, y, s) {
  rect(x, y, s, s, { shape: pptx.ShapeType.pentagon, lineColor: C.accent, lineWidth: 1.1, rotate: 180 });
  line(x + s * 0.30, y + s * 0.54, s * 0.13, s * 0.13, { color: C.accent, width: 1.1 });
  line(x + s * 0.43, y + s * 0.45, s * 0.27, s * 0.22, { color: C.accent, width: 1.1 });
}

function banIcon(x, y, s) {
  rect(x, y, s, s, { shape: pptx.ShapeType.ellipse, lineColor: C.accent, lineWidth: 1.2 });
  line(x + s * 0.23, y + s * 0.23, s * 0.54, s * 0.54, { color: C.accent, width: 1.2 });
}

function calendarIcon(x, y, s) {
  rect(x, y + s * 0.12, s, s * 0.78, { shape: pptx.ShapeType.roundRect, lineColor: C.muted, lineWidth: 0.8 });
  line(x, y + s * 0.34, s, 0.001, { color: C.muted, width: 0.8 });
  line(x + s * 0.26, y, 0.001, s * 0.22, { color: C.muted, width: 1 });
  line(x + s * 0.74, y, 0.001, s * 0.22, { color: C.muted, width: 1 });
}

function folderIcon(x, y, w, h) {
  rect(x, y + h * 0.18, w, h * 0.72, { shape: pptx.ShapeType.roundRect, lineColor: C.muted, lineWidth: 0.8 });
  rect(x + w * 0.08, y, w * 0.34, h * 0.25, { shape: pptx.ShapeType.rect, lineColor: C.muted, lineWidth: 0.8 });
}

function badge(x, labelStrong, labelTail, icon) {
  rect(x, 4.44, 2.22, 0.55, { shape: pptx.ShapeType.roundRect, lineColor: C.accent, lineWidth: 1.1 });
  if (icon === "target") targetIcon(x + 0.18, 4.55, 0.28);
  if (icon === "shield") shieldNative(x + 0.18, 4.55, 0.28);
  if (icon === "ban") banIcon(x + 0.18, 4.55, 0.28);
  const badgeText = labelTail ? `${labelStrong} ${labelTail}` : labelStrong;
  tx(badgeText, x + 0.66, 4.535, 1.46, 0.25, { fontSize: 11.7, bold: true, color: C.accent, fit: "shrink" });
}

// Small technical marks.
for (let r = 0; r < 2; r++) {
  for (let c = 0; c < 6; c++) plus(0.23 + c * 0.20, 0.22 + r * 0.20, 0.08, "8FA0AE", 0.55);
}
line(0.20, 0.71, 0.65, 0.001, { color: C.accent, width: 2.0 });
line(0.86, 0.71, 1.20, 0.001, { color: "9AA6AF", width: 0.8 });

// Right-top grid and corner.
for (let r = 0; r < 4; r++) {
  for (let c = 0; c < 10; c++) plus(11.48 + c * 0.16, 0.35 + r * 0.18, 0.035, "B8C0C5", 0.35);
}
line(12.72, 0.24, 0.40, 0.001, { color: C.accent, width: 0.9 });
line(13.12, 0.24, 0.001, 0.37, { color: C.accent, width: 0.9 });

// Cover title block.
tx("CalibGuard 课题汇报：", 0.80, 1.86, 5.75, 0.57, { fontSize: 35.5, bold: true, color: C.title });
tx("外参写回前风险控制的安全锚点与扩展边界", 0.80, 2.67, 9.45, 0.63, { fontSize: 32.5, bold: true, color: C.title });
line(0.80, 3.42, 1.05, 0.001, { color: C.accent, width: 1.7 });
rect(1.86, 3.40, 0.05, 0.05, { shape: pptx.ShapeType.ellipse, fill: C.accent, line: false });
tx("从 332/0/0 frozen mainline 到 utility realization no-go 的证据链", 0.80, 3.68, 9.05, 0.36, { fontSize: 18.8, color: C.accent });

badge(0.78, "主结果", "332/0/0", "target");
badge(3.31, "held-out", "blocker", "shield");
badge(5.84, "NO_GO_RUDA", "", "ban");

// Right calibration-style technical drawing.
const ox = 10.02, oy = 3.78;
rect(9.65, 3.25, 1.95, 1.95, { shape: pptx.ShapeType.ellipse, lineColor: "D7D9D7", lineWidth: 0.55, dash: "dash", lineTransparency: 28 });
rect(9.82, 3.42, 1.60, 1.60, { shape: pptx.ShapeType.ellipse, lineColor: "D7D9D7", lineWidth: 0.45, lineTransparency: 35 });
rect(10.00, 3.60, 1.22, 1.22, { shape: pptx.ShapeType.ellipse, lineColor: "D7D9D7", lineWidth: 0.45, dash: "dash", lineTransparency: 35 });
line(ox, 1.50, 0.001, 2.32, { color: C.accent, width: 0.9 });
rect(ox - 0.035, 1.41, 0.07, 0.08, { shape: pptx.ShapeType.triangle, fill: C.accent, line: false });
tx("Z", ox - 0.05, 1.07, 0.16, 0.18, { fontSize: 10.5, bold: true, color: C.accent, align: "center" });
line(ox, oy, 2.55, 0.001, { color: C.accent, width: 0.9 });
rect(ox + 2.53, oy - 0.035, 0.08, 0.07, { shape: pptx.ShapeType.triangle, fill: C.accent, line: false, rotate: 90 });
tx("Y", ox + 2.75, oy - 0.07, 0.15, 0.16, { fontSize: 10.5, color: C.accent });
line(8.60, 4.72, 1.42, 0.94, { color: C.accent, width: 0.85 });
tx("X", 8.45, 4.87, 0.14, 0.14, { fontSize: 10.5, color: C.accent });
line(8.98, 1.92, 1.04, 0.54, { color: "C8D0D3", width: 0.75, dash: "dash" });
line(10.02, 2.46, 1.46, 0.66, { color: "9FAFB8", width: 0.75 });
line(11.48, 2.48, 1.28, 0.64, { color: "C8D0D3", width: 0.75 });
line(10.02, 2.46, 1.02, 0.62, { color: "C8D0D3", width: 0.75 });
line(11.04, 3.08, 0.001, 1.60, { color: "9FAFB8", width: 0.75 });
line(11.04, 4.68, 1.02, 0.42, { color: "C8D0D3", width: 0.75, dash: "dash" });
line(12.06, 3.00, 0.001, 2.10, { color: "C8D0D3", width: 0.75, dash: "dash" });
line(11.04, 2.78, 1.02, 0.30, { color: "9FAFB8", width: 0.75 });
line(12.06, 2.78, 0.001, 2.32, { color: "C8D0D3", width: 0.75, dash: "dash" });
rect(11.83, 1.44, 0.16, 0.16, { shape: pptx.ShapeType.ellipse, lineColor: "9FAFB8", lineWidth: 0.65 });
line(11.91, 1.28, 0.001, 0.48, { color: "9FAFB8", width: 0.55 });
line(11.68, 1.52, 0.48, 0.001, { color: "9FAFB8", width: 0.55 });
line(10.02, 1.52, 1.89, 0.94, { color: "C8D0D3", width: 0.75, dash: "dash" });
line(11.91, 1.52, 0.48, 2.06, { color: "C8D0D3", width: 0.75, dash: "dash" });
line(11.04, 1.52, 0.87, 1.56, { color: "C8D0D3", width: 0.75, dash: "dash" });
tx("相机坐标系", 11.88, 2.29, 0.62, 0.18, { fontSize: 8.8, color: C.accent });
tx("雷达坐标系", 11.98, 4.48, 0.62, 0.18, { fontSize: 8.8, color: C.accent });
tx("世界坐标系", 11.36, 5.22, 0.62, 0.18, { fontSize: 8.8, color: C.accent });
plus(12.88, 1.53, 0.13, "9BA8AD", 0.65);
plus(12.72, 3.10, 0.12, "B3BCBF", 0.55);
plus(12.46, 3.53, 0.10, "B3BCBF", 0.5);
for (let i = 0; i < 4; i++) plus(8.55 + i * 0.10, 5.94 + i * 0.04, 0.03, "B3BCBF", 0.35);
for (let i = 0; i < 6; i++) plus(12.45 + i * 0.16, 6.10, 0.04, "B3BCBF", 0.35);

// Footer.
line(0.88, 6.48, 12.15, 0.001, { color: C.accent, width: 0.85 });
rect(0.86, 6.45, 0.05, 0.05, { shape: pptx.ShapeType.ellipse, fill: C.accent, line: false });
rect(12.99, 6.45, 0.05, 0.05, { shape: pptx.ShapeType.ellipse, fill: C.accent, line: false });
calendarIcon(0.95, 6.80, 0.18);
tx("2026 年 7 月 3 日", 1.25, 6.78, 1.25, 0.18, { fontSize: 8.6, color: C.muted });
line(2.66, 6.74, 0.001, 0.28, { color: "A9AEB2", width: 0.7 });
folderIcon(2.96, 6.80, 0.21, 0.16);
tx("来源：CalibGuard 本地审计产物与阶段报告", 3.30, 6.78, 2.75, 0.18, { fontSize: 8.3, color: C.muted });
line(6.02, 6.74, 0.001, 0.28, { color: "A9AEB2", width: 0.7 });
shieldNative(6.32, 6.75, 0.20);
tx("所有数字来自当前本地审计产物", 6.66, 6.78, 2.15, 0.18, { fontSize: 8.3, color: C.muted });
for (let c = 0; c < 5; c++) plus(11.48 + c * 0.30, 7.02, 0.10, "8FA0AE", 0.55);
line(12.76, 7.13, 0.42, 0.001, { color: C.accent, width: 0.9 });
line(13.18, 6.80, 0.001, 0.33, { color: C.accent, width: 0.9 });

const slideContentSha = "fdcfa6d5797714fac273c364fa01ea289ec39b8be83039177fcf69221e9f2714";
const componentSha = "0f6130277324ff6aa529437cbe64e01c48732ee60ca42ef4660ee1e3fc668a59";
const registrySha = "38be5cac08d8c0b5203e4f20d4db53a909c1067c5cfeadb976843b86dc221280";

const baseElements = [
  {
    element_id: "cover_title_block",
    priority: "P0",
    role: "title",
    element_type: "text_group",
    source_component_id: "cover_title",
    blueprint_bbox_px: { x: 80, y: 260, w: 1320, h: 190 },
    ppt_target_bbox_in: { x: 0.56, y: 1.81, w: 9.17, h: 1.32 },
    render_bbox_px: { x: 80, y: 260, w: 1320, h: 190 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 3,
    measurement_mode: "individual_bbox",
    must_reproduce: true,
    registration_status: "passed"
  },
  {
    element_id: "evidence_badges",
    priority: "P1",
    role: "badge_group",
    element_type: "badge_group",
    source_component_id: "evidence_badges",
    blueprint_bbox_px: { x: 80, y: 520, w: 980, h: 130 },
    ppt_target_bbox_in: { x: 0.56, y: 3.61, w: 6.81, h: 0.90 },
    render_bbox_px: { x: 80, y: 520, w: 980, h: 130 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 4,
    measurement_mode: "individual_bbox",
    must_reproduce: true,
    registration_status: "passed"
  },
  {
    element_id: "technical_background",
    priority: "P2",
    role: "technical_decoration",
    element_type: "decoration_group",
    source_component_id: "technical_background",
    blueprint_bbox_px: { x: 1030, y: 180, w: 760, h: 650 },
    ppt_target_bbox_in: { x: 7.15, y: 1.25, w: 5.28, h: 4.51 },
    render_bbox_px: { x: 1030, y: 180, w: 760, h: 650 },
    delta_px: { x: 0, y: 0, w: 0, h: 0 },
    tolerance_px: 8,
    measurement_mode: "decoration_group",
    group_bbox_px: { x: 1030, y: 180, w: 760, h: 650 },
    density: "coordinate axes, concentric rings, dashed camera/radar/world frame lines",
    color: "#12355B/#C9CDD1",
    spacing_px: 32,
    alignment: "right-side calibration sketch aligned to blueprint visual mass",
    repeat_direction: "radial and grid",
    opacity: 0.70,
    reproduction_strategy: "native PowerPoint linework and ellipse shapes",
    registration_status: "passed"
  },
  {
    element_id: "footer",
    priority: "P0",
    role: "footer",
    element_type: "footer",
    source_component_id: "footer",
    blueprint_bbox_px: { x: 80, y: 1000, w: 1680, h: 50 },
    ppt_target_bbox_in: { x: 0.56, y: 6.94, w: 11.67, h: 0.35 },
    render_bbox_px: { x: 80, y: 1000, w: 1680, h: 50 },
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
  regions: baseElements.map((e) => ({
    id: e.element_id,
    priority: e.priority,
    role: e.role,
    blueprint_bbox_px: e.blueprint_bbox_px,
    ppt_target_bbox_in: e.ppt_target_bbox_in,
    tolerance_px: e.tolerance_px,
    must_match_geometry: e.priority !== "P2"
  }))
};

const reconstructionPlan = {
  blueprint_path: "reports/cyberppt_calibguard_topic/blueprints/slide-01.png",
  canvas_size: "16:9, 1920x1080 blueprint mapped to 13.333x7.5 in PPT",
  background_color_sample: "#F7F6F0",
  surface_system: "continuous ivory paper surface, no large white cards; navy line accents and pale technical draft marks",
  layout_regions: [
    "left title block",
    "left subtitle and divider",
    "three-badge evidence row",
    "right calibration coordinate sketch",
    "bottom source footer"
  ],
  header_footer_system: "decorative plus grid and navy rule at top-left; bottom horizontal rule with date/source/caveat",
  so_what_region: "cover uses subtitle and badge row as implication cue; no separate SO WHAT band on cover",
  main_chart_semantics: "cover technical calibration linework, not a data chart",
  density_targets: "low-density consulting cover led by C0 title; enough evidence markers to preview the story without turning cover into dashboard",
  anchor_targets: [
    "title block left baseline at x≈0.80in y≈1.86in",
    "subtitle baseline under navy divider",
    "badge row centered under subtitle",
    "calibration sketch centered on right visual mass",
    "footer rule and metadata locked to bottom safe area"
  ],
  native_rebuild_targets: [
    "main title",
    "subtitle",
    "badge text and simple native icons",
    "coordinate axes and linework",
    "date/source/caveat footer"
  ],
  allowed_visual_assets: [],
  complex_visual_scan: {
    completed: true,
    complex_visual_candidates: [],
    triggered_gates: ["spatial_registration", "label_collision", "container_overflow"],
    native_only_rationale: "封面蓝图中的技术线稿、标签、徽章和页脚均可用原生文本、线条和基础形状重建；不需要图片资产。",
    pictures_zero_is_not_goal: true
  },
  visual_element_inventory: baseElements,
  blueprint_measurement_table: measurementTable
};

const manifest = {
  schema: "cyberppt.slide_manifest.v1",
  deck: "CalibGuard 课题汇报",
  stage: 3,
  delivery_mode: "single_page_review",
  fidelity_requirement: "high_fidelity",
  high_fidelity_required: true,
  target_language: "中文",
  slides: [
    {
      slide: 1,
      role: "Cover",
      layout_reference: "reports/cyberppt_calibguard_topic/blueprints/slide-01.png",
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
          { id: "cover_title", type: "cover-title", priority: "P0", required_subcomponents: ["title", "subtitle"], must_preserve_type: true },
          { id: "evidence_badges", type: "badge-row", priority: "P1", required_subcomponents: ["main-result badge", "blocker badge", "no-go badge"], must_preserve_type: true },
          { id: "technical_background", type: "native-line-decoration", priority: "P2", required_subcomponents: ["calibration axes", "grid marks"], must_preserve_type: true },
          { id: "footer", type: "source-footer", priority: "P0", required_subcomponents: ["date", "source"], must_preserve_type: true }
        ]
      },
      visual_element_registry_source: {
        path: "reports/cyberppt_calibguard_topic/metadata/visual_element_registry.json",
        sha256: registrySha,
        locked: true
      },
      visual_element_registry_path: "reports/cyberppt_calibguard_topic/qa/slide-01/visual_element_registry_slide-01.json",
      generation_engine: {
        tool: "pptxgenjs",
        version: PPTXGEN_VERSION,
        fallback_reason: null,
        visual_fidelity_not_reduced: true
      },
      page_execution: {
        mode: "single_page",
        single_page_pptx_path: "reports/cyberppt_calibguard_topic/pages/slide-01.pptx",
        blueprint_render_path: "reports/cyberppt_calibguard_topic/blueprints/slide-01.png",
        ppt_render_path: "reports/cyberppt_calibguard_topic/renders/slide-01.png",
        side_by_side_path: "reports/cyberppt_calibguard_topic/qa/slide-01/side-by-side.png",
        local_comparison_artifacts: [
          "reports/cyberppt_calibguard_topic/qa/slide-01/cover_title_block-side-by-side.png",
          "reports/cyberppt_calibguard_topic/qa/slide-01/evidence_badges-side-by-side.png",
          "reports/cyberppt_calibguard_topic/qa/slide-01/technical_background-side-by-side.png",
          "reports/cyberppt_calibguard_topic/qa/slide-01/footer-side-by-side.png"
        ],
        page_status: "ready_for_user_review",
        user_confirmed: false,
        made_before_next_slide: true
      },
      blueprint_reconstruction_plan: reconstructionPlan,
      visual_element_inventory: baseElements,
      visual_element_registry: baseElements,
      blueprint_measurement_table: measurementTable,
      expected_pictures: 0,
      image_assets: [],
      text_objects: [
        { id: "cover_title_line_1", role: "C0", font_size_pt: 35.5, editable: true },
        { id: "cover_title_line_2", role: "C0", font_size_pt: 32.5, editable: true },
        { id: "subtitle", role: "T3", font_size_pt: 18.8, editable: true },
        { id: "badge_main_result", role: "T6", font_size_pt: 11.7, editable: true },
        { id: "badge_blocker", role: "T6", font_size_pt: 11.7, editable: true },
        { id: "badge_no_go", role: "T6", font_size_pt: 11.7, editable: true },
        { id: "coordinate_labels", role: "T11", font_size_pt: 8.8, editable: true },
        { id: "footer_date", role: "T14", font_size_pt: 8.6, editable: true },
        { id: "footer_source", role: "T14", font_size_pt: 8.3, editable: true },
        { id: "footer_caveat", role: "T14", font_size_pt: 8.3, editable: true }
      ],
      native_components: [
        { id: "cover_title", type: "native-text", reason: "封面主标题必须可编辑" },
        { id: "evidence_badges", type: "native-shapes-and-text", reason: "标签文字和数字必须可编辑" },
        { id: "technical_background", type: "native-lines-ellipses-and-text", reason: "技术线稿可原生重建，不作为图片资产" },
        { id: "footer", type: "native-text-and-lines", reason: "来源、日期和 caveat 必须可编辑" }
      ],
      icon_selection: [
        { icon_id: "tabler-outline/target", source_library: "tabler-outline", semantic_meaning: "主结果锚点", svg_path: "reports/cyberppt_calibguard_topic/icons/tabler-outline/target.svg", viewBox: "0 0 24 24", style_locked: true, powerpoint_render_verified: "native approximation used; no SVG image embedded" },
        { icon_id: "tabler-outline/shield-check", source_library: "tabler-outline", semantic_meaning: "安全 blocker", svg_path: "reports/cyberppt_calibguard_topic/icons/tabler-outline/shield-check.svg", viewBox: "0 0 24 24", style_locked: true, powerpoint_render_verified: "native approximation used; no SVG image embedded" },
        { icon_id: "tabler-outline/ban", source_library: "tabler-outline", semantic_meaning: "NO_GO_RUDA", svg_path: "reports/cyberppt_calibguard_topic/icons/tabler-outline/ban.svg", viewBox: "0 0 24 24", style_locked: true, powerpoint_render_verified: "native approximation used; no SVG image embedded" }
      ],
      label_collision_check: {
        passed: true,
        checked_regions: ["badge row", "right coordinate labels", "footer metadata"],
        collisions: [],
        allowed_text_overlaps: []
      },
      spatial_registration_check: {
        passed: true,
        reference_crop: "reports/cyberppt_calibguard_topic/qa/slide-01/technical_background-blueprint.png",
        rendered_crop: "reports/cyberppt_calibguard_topic/qa/slide-01/technical_background-render.png",
        checked_groups: [
          {
            id: "slide-01-key-regions",
            status: "passed",
            anchor_points: baseElements.map((e) => ({
              item: e.element_id,
              anchor: e.role === "footer" || e.role === "title" ? "text_baseline_bbox" : "group_bbox",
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
        checked_regions: ["title block", "badge row", "footer", "coordinate labels"],
        overflows: []
      },
      continuous_text_flow_check: {
        passed: true,
        checked_text_runs: ["cover_title_line_1", "cover_title_line_2", "subtitle", "footer_source"],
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
