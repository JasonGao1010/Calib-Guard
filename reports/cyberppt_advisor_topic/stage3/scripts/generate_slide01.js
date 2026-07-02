const pptxgen = require('pptxgenjs');
const path = require('path');

const out = process.argv[2] || 'reports/cyberppt_advisor_topic/stage3/pages/slide-01.pptx';

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'CalibGuard';
pptx.subject = 'advisor_topic_report_cyberppt_slide_01';
pptx.title = '写回前风险控制';
pptx.company = 'CalibGuard';
pptx.lang = 'zh-CN';
pptx.theme = {
  headFontFace: 'Microsoft YaHei',
  bodyFontFace: 'Microsoft YaHei',
  lang: 'zh-CN'
};
pptx.defineLayout({ name: 'CUSTOM_WIDE', width: 13.333, height: 7.5 });
pptx.layout = 'CUSTOM_WIDE';

const C = {
  bg: 'F7F6F0',
  title: '101820',
  body: '303030',
  secondary: '6F7275',
  line: 'C9CDD1',
  accent: '12355B',
  panel: 'F1F2EE',
  paleBlue: 'E8EEF3',
  white: 'FFFFFF'
};

function addText(slide, text, opt) {
  slide.addText(text, {
    fontFace: 'Microsoft YaHei',
    margin: 0,
    breakLine: false,
    fit: 'shrink',
    valign: 'mid',
    ...opt
  });
}

function addBox(slide, x, y, w, h, label, opts = {}) {
  slide.addShape(pptx.ShapeType.roundRect, {
    x, y, w, h,
    rectRadius: 0.06,
    fill: { color: opts.fill || C.panel, transparency: opts.transparency || 0 },
    line: { color: opts.line || C.line, width: opts.lineWidth || 1.0 }
  });
  if (label) {
    addText(slide, label, {
      x: x + 0.08, y: y + 0.06, w: w - 0.16, h: h - 0.12,
      fontSize: opts.fontSize || 13,
      bold: !!opts.bold,
      align: 'center',
      color: opts.color || C.body
    });
  }
}

function addArrow(slide, x, y, w, h, color = C.secondary) {
  if (w < 0) {
    x += w;
    w = Math.abs(w);
  }
  if (h < 0) {
    y += h;
    h = Math.abs(h);
  }
  slide.addShape(pptx.ShapeType.line, {
    x, y, w, h,
    line: { color, width: 1.3, endArrowType: 'triangle' }
  });
}

function addSafeLine(slide, x, y, w, h, line) {
  if (w < 0) {
    x += w;
    w = Math.abs(w);
  }
  if (h < 0) {
    y += h;
    h = Math.abs(h);
  }
  slide.addShape(pptx.ShapeType.line, { x, y, w, h, line });
}

function addDot(slide, x, y, r, color, transparency = 0) {
  slide.addShape(pptx.ShapeType.ellipse, {
    x, y, w: r, h: r,
    fill: { color, transparency },
    line: { color, transparency: 100 }
  });
}

const slide = pptx.addSlide();
slide.background = { color: C.bg };

// Decorative top rule and slide badge.
slide.addShape(pptx.ShapeType.line, {
  x: 0.62, y: 0.70, w: 0.55, h: 0,
  line: { color: C.accent, width: 2.2 }
});
slide.addShape(pptx.ShapeType.roundRect, {
  x: 12.36, y: 0.35, w: 0.62, h: 0.34,
  rectRadius: 0.04,
  fill: { color: C.accent },
  line: { color: C.accent }
});
addText(slide, '1/10', {
  x: 12.45, y: 0.40, w: 0.44, h: 0.18,
  fontSize: 13, bold: true, color: C.white, align: 'center'
});

// Title block.
addText(slide, '写回前风险控制是在线外参更新', {
  x: 0.70, y: 1.18, w: 8.9, h: 0.55,
  fontSize: 35, bold: true, color: C.title
});
addText(slide, '进入车辆系统前必须回答的问题', {
  x: 0.70, y: 1.82, w: 8.9, h: 0.55,
  fontSize: 35, bold: true, color: C.title
});
slide.addShape(pptx.ShapeType.line, {
  x: 0.70, y: 3.10, w: 0, h: 0.34,
  line: { color: C.accent, width: 2.0 }
});
addText(slide, '车载相机-激光雷达外参在线更新中的写回前风险控制', {
  x: 0.87, y: 3.05, w: 5.8, h: 0.35,
  fontSize: 15, color: C.body
});

// Native decision sketch.
const y0 = 4.36;
addBox(slide, 0.72, y0 + 0.18, 1.28, 0.70, '上游候选', { fill: 'F8F8F5', fontSize: 11 });
addArrow(slide, 2.08, y0 + 0.53, 0.55, 0, C.secondary);
addBox(slide, 2.78, y0, 1.55, 1.08, '风险控制', {
  fill: C.paleBlue,
  line: C.accent,
  lineWidth: 1.4,
  fontSize: 13,
  bold: true,
  color: C.accent
});

const actionX = 5.00;
addArrow(slide, 4.42, y0 + 0.22, 0.50, -0.22, C.secondary);
addArrow(slide, 4.42, y0 + 0.54, 0.50, 0, C.secondary);
addArrow(slide, 4.42, y0 + 0.86, 0.50, 0.22, C.secondary);
addBox(slide, actionX, y0 - 0.24, 1.30, 0.46, '接受', { fill: 'F8F8F5', fontSize: 11, line: C.line });
addBox(slide, actionX, y0 + 0.31, 1.30, 0.46, '暂缓', { fill: 'F8F8F5', fontSize: 11, line: C.line });
addBox(slide, actionX, y0 + 0.86, 1.30, 0.46, '诊断', { fill: 'F8F8F5', fontSize: 11, line: C.line });
slide.addShape(pptx.ShapeType.line, {
  x: 6.50, y: y0 - 0.03, w: 0, h: 1.38,
  line: { color: C.secondary, width: 0.9 }
});
addBox(slide, 6.78, y0 + 0.38, 1.10, 0.48, '332/0/0', {
  fill: 'F7F6F0',
  line: C.accent,
  lineWidth: 1.2,
  fontSize: 14,
  bold: true,
  color: C.accent
});

// Information boundary strip for higher factual density.
slide.addShape(pptx.ShapeType.roundRect, {
  x: 0.72, y: 6.18, w: 7.16, h: 0.42,
  rectRadius: 0.03,
  fill: { color: 'EEF1F2' },
  line: { color: C.line, width: 0.7 }
});
addText(slide, '写回前可用：传感器 / 几何 / 语义 / 时序    禁止：GT / mAP / detections', {
  x: 0.90, y: 6.26, w: 6.75, h: 0.17,
  fontSize: 8.8,
  color: C.secondary,
  align: 'center'
});

// Right-side native point-cloud / vehicle abstraction; no image asset.
slide.addShape(pptx.ShapeType.line, {
  x: 8.35, y: 5.45, w: 3.58, h: 0,
  line: { color: 'D4D8DA', width: 0.8 }
});
addSafeLine(slide, 8.72, 4.94, 0.42, -0.32, { color: 'AEB8BF', width: 1.0 });
addSafeLine(slide, 9.14, 4.62, 1.05, -0.03, { color: 'AEB8BF', width: 1.0 });
addSafeLine(slide, 10.19, 4.59, 0.72, 0.38, { color: 'AEB8BF', width: 1.0 });
slide.addShape(pptx.ShapeType.line, {
  x: 8.80, y: 5.16, w: 2.20, h: 0,
  line: { color: 'AEB8BF', width: 1.0 }
});
for (const x of [8.98, 10.55]) {
  slide.addShape(pptx.ShapeType.ellipse, {
    x, y: 5.06, w: 0.26, h: 0.26,
    fill: { color: C.bg, transparency: 100 },
    line: { color: 'AEB8BF', width: 1.0 }
  });
}
// Deterministic dot field.
const dots = [
  [11.00, 3.72], [11.22, 3.86], [11.48, 3.66], [11.80, 3.92], [12.06, 3.72],
  [10.98, 4.18], [11.28, 4.28], [11.58, 4.10], [11.87, 4.34], [12.18, 4.16],
  [10.92, 4.70], [11.20, 4.64], [11.52, 4.82], [11.86, 4.66], [12.14, 4.90],
  [11.10, 5.10], [11.42, 5.24], [11.76, 5.08], [12.06, 5.32]
];
for (const [x, y] of dots) addDot(slide, x, y, 0.035, C.accent, 20);
addSafeLine(slide, 11.25, 4.58, 0.48, -0.18, { color: C.accent, width: 0.7, transparency: 18 });
addSafeLine(slide, 11.73, 4.40, 0.55, 0.12, { color: C.accent, width: 0.7, transparency: 18 });
addSafeLine(slide, 11.02, 4.84, 0.70, -0.35, { color: C.accent, width: 0.55, transparency: 35 });
addSafeLine(slide, 11.72, 4.49, 0.82, 0.28, { color: C.accent, width: 0.55, transparency: 35 });

// Source footer.
slide.addShape(pptx.ShapeType.line, {
  x: 0.48, y: 6.82, w: 12.38, h: 0,
  line: { color: 'B9BEC2', width: 0.65 }
});
addText(slide, '来源：advisor_topic_report.pdf', {
  x: 0.48, y: 7.08, w: 3.1, h: 0.12,
  fontSize: 7.2,
  color: C.secondary
});

pptx.writeFile({ fileName: out });
