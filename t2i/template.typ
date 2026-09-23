// BubbleReply 本地出图模板。
//
// 版式参照 AstrBot 自带的 base.html：暖白纸底 + 蓝色强调（列表标记 / 链接）+ 分节细线 +
// 填充引用块 + 带边框的代码块 + 表头底色与斑马纹。但**不引任何外部资源**——AstrBot 那个
// 模板靠 CDN 加载 MiSans 字体、marked 和 shiki，这里全部换成系统字体与 Typst 原生能力，
// 所以离线可渲染，也没有「正文逃进 JS 字面量」的注入面。
//
// 几个实测出来的写法约束（改模板前先看）：
//   * 细线用 0.6pt：0.5pt 是亚像素，会被抗锯齿糊成两行浅灰，看不见清晰的一像素线。
//   * `#show quote.where(block: true)` 匹配不上，必须用无条件的 `#show quote`。
//   * 列表标记只能用 `marker: (...)` 数组形式着色；`enum` 没有 `marker` 参数，
//     有序列表要用 `numbering` 着色。
//   * 字体族由 Python 侧按配置生成、经 font_paths 注入（Typst 按字体内部 name 表匹配
//     族名，不做别名）。西文族在前、中文族在后，逐字符回退：
//
//   {{ font_stack }}
//
// 可读性的关键不是画得多好看，而是每行字少一点：聊天平台按宽度适配图片，所以
// 每行字数越少，字在手机上就越大。{{ page_width_pt }} 由 Python 侧按
// 「每行字数 × 字号」算出来。

#set page(
  width: {{ page_width_pt }},
  height: auto,
  margin: {{ margin_pt }},
  fill: rgb("#fbfbfa"),
)

#set text(
  font: ({{ font_stack }}),
  size: {{ font_size_pt }},
  fill: rgb("#202224"),
)

// 行高 1.72、段间距 0.9em，对齐 base.html 的排版节奏。
#set par(justify: false, leading: 0.72em, spacing: 0.9em)

// ---- 页眉：AstrBot 标识 + 插件名与版本（参照 base.html 的 masthead）----
// 四角星用 polygon 画，不搬 AstrBot 的 SVG 资源，避免把别人的品牌素材放进本仓库。
#let sparkle(color: rgb("#2f86bd"), size: 12pt) = polygon(
  fill: color,
  (0pt, -0.5 * size), (0.13 * size, -0.13 * size), (0.5 * size, 0pt),
  (0.13 * size, 0.13 * size), (0pt, 0.5 * size), (-0.13 * size, 0.13 * size),
  (-0.5 * size, 0pt), (-0.13 * size, -0.13 * size),
)

#grid(
  columns: (1fr, auto),
  align: (left, right),
  gutter: 10pt,
  box(baseline: 12%)[#sparkle()],
  text(size: 1.05em, weight: "bold")[AstrBot],
  text(size: 0.8em, fill: rgb("#666b70"))[{{ plugin_name }} · v{{ plugin_version }}],
)
#v(6pt)
#line(length: 100%, stroke: 0.6pt + rgb("#d9dcde"))
#v(9pt)

// ---- 标题：h2 带顶部细线做分节 ----
#set heading(numbering: none)
#show heading.where(level: 1): it => block(
  width: 100%, above: 0.2em, below: 0.64em,
)[#text(size: 1.62em, weight: "bold")[#it.body]]

#show heading.where(level: 2): it => block(
  width: 100%, above: 1.15em, below: 0.5em,
  stroke: (top: 0.6pt + rgb("#d4d8db")), inset: (top: 0.5em),
)[#text(size: 1.3em, weight: "bold")[#it.body]]

#show heading.where(level: 3): it => block(
  width: 100%, above: 1em, below: 0.45em,
)[#text(size: 1.12em, weight: "bold")[#it.body]]

// ---- 引用块：底色 + 上下细线（base.html 也是填充块，不是左侧竖条）----
#show quote: it => block(
  width: 100%, above: 0.9em, below: 0.9em,
  fill: rgb("#f2f3f3"), inset: (x: 9pt, y: 7pt),
  stroke: (top: 0.6pt + rgb("#d9dcde"), bottom: 0.6pt + rgb("#d9dcde")),
)[#text(fill: rgb("#4d5256"))[#it.body]]

// ---- 列表：标记用强调色 ----
#set list(indent: 1.1em, marker: (text(fill: rgb("#2f86bd"))[•],))
#set enum(
  indent: 1.1em,
  numbering: (..n) => text(fill: rgb("#2f86bd"))[#n.pos().first().],
)

// ---- 代码 ----
// 注意：必须 `it => ... [ #it ]` 把原元素放回替换结果里。写成 `#show raw: box(...)`
// 是把代码整体换成一个空盒子——样式还在、代码全没了（踩过）。
#show raw.where(block: false): it => box(
  fill: rgb("#f4f5f5"), inset: (x: 3pt, y: 0.5pt), outset: (y: 1pt),
  radius: 2pt, stroke: 0.6pt + rgb("#d4d8db"),
)[#it]
#show raw.where(block: true): it => block(
  width: 100%, above: 0.9em, below: 0.9em,
  fill: rgb("#f4f5f5"), inset: 9pt, radius: 3pt,
  stroke: 0.6pt + rgb("#d9dcde"),
)[#it]
#set raw(tab-size: 2)

// ---- 表格：表头底色 + 斑马纹 + 细边框 ----
#set table(
  stroke: 0.6pt + rgb("#d9dcde"),
  inset: (x: 7pt, y: 5pt),
  fill: (col, row) => if row == 0 {
    rgb("#eef1f2")
  } else if calc.even(row) {
    rgb("#f7f8f8")
  },
)

// ---- 其他 ----
#show link: it => underline(text(fill: rgb("#2f86bd"))[#it.body])
#show strike: set text(fill: rgb("#666b70"))

{{ body }}
