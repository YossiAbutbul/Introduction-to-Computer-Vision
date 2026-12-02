// build_report.js - builds report.docx for Maman 12.
// Numbers and figures are read from ../outputs (downloaded from Kaggle),
// so they always match the last run.
// Run from maman02/report:  node build_report.js  [other_name.docx]

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, WidthType, BorderStyle, HeadingLevel, PageBreak, Footer, PageNumber, LevelFormat,
  Math: OMath, MathRun, MathRoundBrackets, MathFunction,
} = require("docx");

const OUT = path.join(__dirname, "..", "outputs");
const FONT = "Calibri";
const SIZE = 22;                   // 11 pt

// ---------------------------------------------------------------- data

const readJson = (...p) => JSON.parse(fs.readFileSync(path.join(OUT, ...p), "utf8"));
const f = (x, d) => Number(x).toFixed(d);
const pct = (x, d = 1) => f(100 * x, d) + "%";
const int = (x) => Number(x).toLocaleString("en-US");

// split sizes from task0_data.py
const split = readJson("data", "trainval_split.json");
const summary = fs.readFileSync(path.join(OUT, "data", "split_summary.txt"), "utf8").split(/\r?\n/);
const nTest = Number(summary[0].match(/test (\d+)/)[1]);
const dogFrac = (name) => Number(summary.find((l) => l.startsWith(name + ":")).match(/dog fraction ([\d.]+)/)[1]);

const t1 = readJson("task1_cnn", "metrics.json");
const t1h = readJson("task1_cnn", "history.json");
const t2o = readJson("task1_overfit", "summary.json");
const t2oh = readJson("task1_overfit", "history.json");

// the biggest jump of the val loss after the first epochs
const spikeEpoch = (h) => {
  let best = 5;
  for (let e = 5; e < h.val_loss.length; e++) if (h.val_loss[e] > h.val_loss[best]) best = e;
  return best + 1;
};
const meanEpochTime = (h) => h.epoch_time.reduce((a, b) => a + b, 0) / h.epoch_time.length;

// ---------------------------------------------------------------- text helpers

// Word reverses "224×224" if the whole run is right-to-left, so every string
// is split into Hebrew (RTL) parts and Latin / number (LTR) parts.
const HEB = /[֐-׿]/;
const LTR_CHAR = /[A-Za-z0-9²³×%°_]/;

function splitDirections(text) {
  const parts = [];
  let i = 0;
  while (i < text.length) {
    // "(0.600)" or "(seed=0)": keep the brackets with their Latin content
    if (text[i] === "(") {
      const close = text.indexOf(")", i);
      if (close > i && !HEB.test(text.slice(i, close))) {
        parts.push({ s: text.slice(i, close + 1), rtl: false });
        i = close + 1;
        continue;
      }
    }
    if (LTR_CHAR.test(text[i])) {
      let j = i, last = i;
      while (j < text.length && !HEB.test(text[j])) {
        // ". " ": " ", " ends a phrase - don't let a Latin block cross it
        if (/[.,:;]/.test(text[j]) && text[j + 1] === " ") break;
        if (text[j] === " " && text[j + 1] === "(") break;
        if (LTR_CHAR.test(text[j])) last = j;
        j++;
      }
      parts.push({ s: text.slice(i, last + 1), rtl: false });
      i = last + 1;
    } else {
      let j = i;
      while (j < text.length && !LTR_CHAR.test(text[j])) {
        if (text[j] === "(" && j > i) {
          const close = text.indexOf(")", j);
          if (close > j && !HEB.test(text.slice(j, close))) break;
        }
        j++;
      }
      parts.push({ s: text.slice(i, j), rtl: true });
      i = j;
    }
  }
  return parts;
}

const textRuns = (text, opts = {}) => splitDirections(text).map((p) =>
  new TextRun({ text: p.s, rightToLeft: p.rtl, font: FONT, size: SIZE, sizeComplexScript: SIZE, ...opts }));

const flat = (content, opts) => (Array.isArray(content) ? content : [content])
  .flatMap((c) => (typeof c === "string" ? textRuns(c, opts) : [c]));

function para(content, opts = {}) {
  return new Paragraph({
    bidirectional: true,
    spacing: { after: 100, line: 276 },
    ...opts,
    children: flat(content),
  });
}

function li(content) {
  return new Paragraph({
    bidirectional: true,
    numbering: { reference: "bullets", level: 0 },
    spacing: { after: 60, line: 276 },
    children: flat(content),
  });
}

function label(text) {
  return para(textRuns(text, { bold: true, boldComplexScript: true }), { spacing: { before: 160, after: 60 }, keepNext: true });
}

// y = ReLU(x + F(x)) as a Word equation (ReLU upright, real brackets)
const resEq = () => new OMath({ children: [
  new MathRun("y="),
  new MathFunction({ name: [new MathRun("ReLU")], children: [new MathRoundBrackets({ children: [
    new MathRun("x+F"), new MathRoundBrackets({ children: [new MathRun("x")] })] })] }),
] });

const todo = (text) => textRuns(text, { highlight: "yellow" });

function heading(text, level) {
  return new Paragraph({ heading: level, bidirectional: true, children: textRuns(text) });
}

function caption(content) {
  return para(flat(content, { size: 18, sizeComplexScript: 18, italics: true }),
    { alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 } });
}

// ---------------------------------------------------------------- tables and images

const line = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: line, bottom: line, left: line, right: line };

function cell(content, width, isHead) {
  const opts = { size: 19, sizeComplexScript: 19, bold: isHead, boldComplexScript: isHead };
  const latin = typeof content === "string" && !HEB.test(content);
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    margins: { top: 30, bottom: 30, left: 80, right: 80 },
    children: [new Paragraph({
      bidirectional: !latin,
      alignment: AlignmentType.CENTER,
      children: latin ? [new TextRun({ text: content, font: FONT, size: SIZE, ...opts })]
        : flat(typeof content === "number" ? String(content) : content, opts),
    })],
  });
}

// widths are relative, the table is centred
function table(header, rows, widths) {
  const w = widths.map((x) => Math.round(x * 1000));
  const total = w.reduce((a, b) => a + b, 0);
  return new Table({
    visuallyRightToLeft: true,
    alignment: AlignmentType.CENTER,
    width: { size: total, type: WidthType.DXA },
    columnWidths: w,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, w[i], true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, w[i], false)) })),
    ],
  });
}

// width and height of a PNG from its header
function pngSize(file) {
  const b = fs.readFileSync(file);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}

// one or more images side by side, each widthPx wide (height keeps the aspect)
function images(files, widthPx) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120 },
    keepNext: true,
    children: files.map((rel) => {
      const file = path.join(OUT, rel);
      const [w, h] = pngSize(file);
      return new ImageRun({ type: "png", data: fs.readFileSync(file),
        transformation: { width: widthPx, height: Math.round(widthPx * h / w) } });
    }),
  });
}

const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

// ---------------------------------------------------------------- content

const body = [];
const add = (...x) => body.push(...x);
let fig = 0;
const figNo = () => ++fig;

// ----- title page
add(
  para(textRuns("מבוא לראייה ממוחשבת (22928)", { size: 36, sizeComplexScript: 36, bold: true, boldComplexScript: true }),
    { alignment: AlignmentType.CENTER, spacing: { before: 3600, after: 200 } }),
  para(textRuns("ממ\"ן 12, סמסטר 2027א", { size: 28, sizeComplexScript: 28 }),
    { alignment: AlignmentType.CENTER, spacing: { after: 1600 } }),
  para(["שם: ", ...todo("[שם מלא]")], { alignment: AlignmentType.CENTER }),
  para(["ת.ז.: ", ...todo("[מספר]")], { alignment: AlignmentType.CENTER }),
  pageBreak(),
);

// ----- code and data
const nTrain = split.train.length, nVal = split.val.length;
add(
  heading("הקוד והנתונים", HeadingLevel.HEADING_1),
  li("הרצתי הכל ב-Kaggle על GPU מסוג " + t1.gpu + ", כך שכל זמני האימון נמדדו על אותה מכונה. את ההרצה עושה המחברת kaggle_run.ipynb."),
  li("הפונקציות המשותפות נמצאות ב-utils: טעינת הנתונים (data.py), המודל (models.py), לולאת האימון (train.py), המדדים והגרפים."),
  table(["קובץ", "משימה"], [
    ["task0_data.py", "הכנת הנתונים"],
    ["task1_cnn.py", "1.1"],
    ["task1_overfit.py", "1.2"],
  ], [3.2, 1.6]),
  para(""),

  heading("חלוקת הנתונים", HeadingLevel.HEADING_2),
  li("השתמשתי בחלוקה הרשמית: " + int(nTrain + nVal) + " תמונות trainval ו-" + int(nTest) + " תמונות test."),
  li("את trainval חילקתי ל-" + int(nTrain) + " אימון ו-" + int(nVal) + " ולידציה (80/20). בכל אחד מ-37 הגזעים ערבבתי את התמונות (seed=0) והעברתי 20% לולידציה."),
  li("החלוקה נשמרת בקובץ splits/trainval_split.json וכל המשימות טוענות אותו, כך שכולן עובדות על אותן תמונות."),
  li("את התוויות קראתי מקבצי annotations/trainval.txt ו-test.txt. מספר הגזע הוא 0 עד 36, ומין החיה 0 לחתול ו-1 לכלב. כלב הוא המחלקה החיובית."),
  li("הנתונים לא מאוזנים: " + pct(dogFrac("train")) + " מתמונות האימון הן כלבים, וב-test " + pct(dogFrac("test")) + ". מסווג שתמיד עונה \"כלב\" יקבל " + pct(dogFrac("test")) + " accuracy, ולכן חשוב להסתכל גם על המדדים האחרים."),
  images(["data/breed_counts.png"], 620),
  caption("איור " + figNo() + ": מספר התמונות בכל גזע באימון ובולידציה."),

  heading("עיבוד התמונות", HeadingLevel.HEADING_2),
  li("כל התמונות מנורמלות לפי הממוצע וסטיית התקן של ImageNet."),
  li("באימון (augmentation): חיתוך אקראי של 50%-100% מהשטח ושינוי גודל ל-224×224, היפוך אופקי, ושינוי אקראי קטן של הבהירות, הניגודיות והרוויה, בעוצמה של עד 0.2."),
  li("בולידציה וב-test: שינוי גודל הצלע הקצרה ל-255 וחיתוך מרכזי של 224×224."),
  images(["data/samples.png"], 560),
  caption("איור " + figNo() + ": שורה עליונה - התמונה המקורית, שתי השורות התחתונות - שתי הגרלות של ה-augmentation."),
);

// ---------------------------------------------------------------- task 1.1

const cm = t1.confusion_matrix;               // rows true cat/dog, cols predicted
const nCat = cm[0][0] + cm[0][1], nDog = cm[1][0] + cm[1][1];
const best = t1h.best_epoch;

add(
  heading("משימה 1.1 - רשת קונבולוציה מאפס, חתול או כלב", HeadingLevel.HEADING_1),

  heading("הארכיטקטורה", HeadingLevel.HEADING_2),
  li("בניתי רשת בסגנון ResNet קטן: stem שמקטין את התמונה פי 4, ארבעה שלבים של residual blocks, וראש סיווג."),
  li(["כל residual block הוא שתי קונבולוציות 3×3 עם BatchNorm ו-ReLU וחיבור מעקף: ", resEq(), ". בבלוק הראשון של שלבים 2-4 הקונבולוציה עם stride 2, ובמעקף יש קונבולוציה 1×1 עם stride 2 כדי שהגדלים יתאימו."]),
  li("בסוף global average pooling במקום flatten, כך שלראש יש רק 257 פרמטרים."),
  table(["שלב", "שכבות", "גודל הפלט"], [
    ["קלט", "", "224×224×3"],
    ["stem", "conv 3×3 stride 2, conv 3×3, max pool stride 2", "56×56×32"],
    ["שלב 1", "2 residual blocks", "56×56×32"],
    ["שלב 2", "2 residual blocks, the first with stride 2", "28×28×64"],
    ["שלב 3", "2 residual blocks, the first with stride 2", "14×14×128"],
    ["שלב 4", "2 residual blocks, the first with stride 2", "7×7×256"],
    ["ראש", "global avg pool, dropout 0.3, linear", "1 (logit)"],
  ], [1.2, 4.2, 1.6]),
  para(""),
  li("הפלט הוא logit אחד, ואחרי sigmoid מתקבלת ההסתברות שבתמונה יש כלב."),
  li("בחרתי רשת קטנה, כ-2.8 מיליון פרמטרים, כי יש רק " + int(nTrain) + " תמונות אימון, ורשת גדולה יותר תיטה יותר ל-overfitting."),

  heading("האימון", HeadingLevel.HEADING_2),
  table(["פרמטר", "ערך"], [
    ["loss", "BCEWithLogitsLoss"],
    ["optimizer", "AdamW, lr=0.001, weight decay=0.05"],
    ["learning rate schedule", "cosine, מ-0.001 עד 0"],
    ["epochs", String(t1.epochs)],
    ["batch size", "64"],
    ["רגולריזציה", "augmentation, dropout 0.3, weight decay"],
    ["דיוק חישוב", "float16 (mixed precision) על ה-GPU"],
  ], [2.2, 3.6]),
  para(""),
  li("אחרי כל epoch חישבתי loss ו-accuracy על הולידציה ושמרתי את המשקלות של ה-epoch עם ה-loss הנמוך ביותר בולידציה. ה-test שימש רק להערכה הסופית, פעם אחת."),
  li("ה-epoch שנבחר: " + best + " מתוך " + t1.epochs + "."),
  images(["task1_cnn/curves.png"], 620),
  caption("איור " + figNo() + ": עקומות ה-loss וה-accuracy באימון ובולידציה. הקו המקווקו הוא ה-epoch שנבחר."),
  li("האימון והולידציה משתפרים יחד, ובסוף הפער ביניהם קטן: accuracy של " + pct(t1h.train_acc[best - 1]) + " באימון ו-" + pct(t1h.val_acc[best - 1]) + " בולידציה. כלומר אין overfitting משמעותי."),
  li("עד בערך epoch 35 יש בולידציה קפיצות חדות, הגדולה שבהן ב-epoch " + spikeEpoch(t1h) + ". אני חושב שזה בגלל שה-learning rate עדיין גבוה, והסטטיסטיקות של BatchNorm שנשמרו באימון לא מתאימות למשקלות שהשתנו הרבה. לא בדקתי את זה. כשה-learning rate קטן העקומה מתייצבת."),

  heading("התוצאות על ה-test", HeadingLevel.HEADING_2),
  table(["מדד", "ערך"], [
    ["Accuracy", pct(t1.accuracy)],
    ["Precision", pct(t1.precision)],
    ["Recall", pct(t1.recall)],
    ["F1", f(t1.f1, 3)],
    ["ROC-AUC", f(t1.roc_auc, 3)],
    ["Average Precision", f(t1.average_precision, 3)],
  ], [2.2, 1.6]),
  para(""),
  images(["task1_cnn/confusion.png"], 300),
  caption("איור " + figNo() + ": מטריצת בלבול על ה-test, בסף 0.5."),
  li("הרשת טועה יותר על חתולים: " + cm[0][1] + " מתוך " + int(nCat) + " חתולים (" + pct(cm[0][1] / nCat) + ") סווגו ככלב, ורק " + cm[1][0] + " מתוך " + int(nDog) + " כלבים (" + pct(cm[1][0] / nDog) + ") סווגו כחתול."),
  li("כנראה מכיוון שיש פי 2 כלבים באימון, וכשהרשת לא בטוחה היא נוטה לכלב. זה גם מסביר למה ה-Recall גבוה מה-Precision."),
  images(["task1_cnn/roc.png", "task1_cnn/pr.png"], 300),
  caption("איור " + figNo() + ": משמאל עקומת ROC ומימין עקומת Precision-Recall, שתיהן על ה-test."),

  heading("גודל, זמן וזיכרון", HeadingLevel.HEADING_2),
  table(["", "ערך"], [
    ["מספר פרמטרים", int(t1.params)],
    ["FLOPs לתמונה (224×224)", f(t1.flops / 1e9, 2) + " G"],
    ["זמן אימון של " + t1.epochs + " epochs, כולל ולידציה", f(t1.train_time_s / 60, 1) + " דקות"],
    ["זיכרון GPU מקסימלי", f(t1.peak_gpu_mem_mb, 0) + " MB"],
  ], [3.4, 1.8]),
  para(""),
  li("את ה-FLOPs ספרתי עם torch.utils.flop_counter על תמונה אחת. כל פעולת כפל-וחיבור נספרת כ-2 FLOPs."),
  li("הזיכרון הוא torch.cuda.max_memory_allocated, כלומר מה ש-PyTorch הקצה בפועל. זה פחות מ-4% מה-15GB של ה-T4."),
);

// ---------------------------------------------------------------- task 1.2

const st = t2o.at_start, en = t2o.at_end;
add(
  heading("משימה 1.2 - הדגמת overfitting", HeadingLevel.HEADING_1),
  li("השתמשתי באותה רשת בדיוק, עם " + int(t1.params) + " פרמטרים, ושיניתי רק את הגדרות האימון:"),
  table(["", "1.1", "1.2"], [
    ["תמונות אימון", int(nTrain), int(t2o.train_images) + ", 10 מכל גזע"],
    ["augmentation", "כן", "לא"],
    ["dropout", "0.3", "0"],
    ["weight decay", "0.05", "0"],
    ["learning rate", "cosine מ-0.001", "קבוע " + t2o.lr],
    ["epochs", String(t1.epochs), String(t2o.epochs)],
    ["batch size", "64", String(t2o.batch)],
  ], [2.0, 2.0, 2.4]),
  para(""),
  li("הולידציה היא אותן " + int(nVal) + " תמונות כמו ב-1.1. ה-test לא שימש במשימה הזו."),
  li("את ה-loss וה-accuracy של כל epoch שמרתי בקובץ outputs/task1_overfit/epochs.csv."),
  images(["task1_overfit/curves.png"], 620),
  caption("איור " + figNo() + ": עקומות ה-loss וה-accuracy באימון ובולידציה עם 370 תמונות אימון. הקו המקווקו הוא ה-epoch עם ה-loss הנמוך ביותר בולידציה."),
  table(["", "epoch " + t2o.overfit_start_epoch, "epoch " + t2o.epochs], [
    ["train loss", f(st.train_loss, 3), f(en.train_loss, 3)],
    ["train accuracy", pct(st.train_acc), pct(en.train_acc)],
    ["val loss", f(st.val_loss, 3), f(en.val_loss, 3)],
    ["val accuracy", pct(st.val_acc), pct(en.val_acc)],
  ], [2.0, 1.6, 1.6]),
  para(""),

  label("1. אילו שינויים עשיתי כדי לעודד overfitting"),
  li("הקטנתי את קבוצת האימון ל-" + t2o.train_images + " תמונות, ביטלתי את ה-augmentation, את ה-dropout ואת ה-weight decay, השארתי learning rate קבוע והגדלתי ל-" + t2o.epochs + " epochs."),
  li("עם מעט תמונות שחוזרות בדיוק אותו דבר בכל epoch, לרשת עם 2.8 מיליון פרמטרים קל לזכור כל תמונה."),

  label("2. באיזה epoch התחיל ה-overfitting"),
  li("ה-loss בולידציה הכי נמוך ב-epoch " + t2o.overfit_start_epoch + " (" + f(st.val_loss, 3) + "), ומשם הוא עולה עד " + f(en.val_loss, 3) + " בסוף."),
  li("ה-accuracy בולידציה הכי גבוה ב-epoch " + t2o.best_val_acc_epoch + " (" + pct(t2o.best_val_acc) + "), ואחרי זה לא משתפר."),
  li("ה-accuracy באימון מגיע ל-100% ב-epoch " + t2o.first_epoch_train_acc_1 + ". אחרי epoch 20 בערך הפער כבר ברור לגמרי."),

  label("3. איך מזהים overfitting מעקומות הלמידה"),
  li("ה-loss באימון ממשיך לרדת עד " + f(en.train_loss, 3) + ", וה-loss בולידציה מפסיק לרדת ומתחיל לעלות."),
  li("ה-accuracy באימון מגיע ל-100%, ובולידציה נשאר בערך " + pct(en.val_acc) + ". זה כמעט אחוז הכלבים בולידציה (" + pct(dogFrac("val")) + "), כלומר הרשת כמעט לא למדה משהו שעובד על תמונות חדשות."),
  li("ה-loss בולידציה עולה יותר מה-accuracy יורד, כי הרשת נהיית בטוחה מאוד גם בתשובות השגויות."),

  label("4. איך אפשר לצמצם את ה-overfitting"),
  li("יותר תמונות אימון. אותה רשת עם " + int(nTrain) + " תמונות ב-1.1 הגיעה ל-" + pct(t1h.val_acc[t1h.best_epoch - 1]) + " בולידציה."),
  li("augmentation, dropout ו-weight decay (מה שביטלתי)."),
  li("early stopping: לקחת את המשקלות מה-epoch עם ה-loss הנמוך בולידציה."),
  li("learning rate שיורד במהלך האימון, או רשת קטנה יותר."),
  li("להתחיל ממשקלות של רשת שאומנה מראש, כלומר transfer learning. זה מה שנעשה במשימה 2."),
);

// ---------------------------------------------------------------- document

const headingStyle = (id, name, size, before, outline) => ({
  id, name, basedOn: "Normal", next: "Normal", quickFormat: true,
  run: { font: FONT, size, sizeComplexScript: size, bold: true, boldComplexScript: true, color: "000000" },
  paragraph: { spacing: { before, after: 120 }, keepNext: true, outlineLevel: outline },
});

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: SIZE, sizeComplexScript: SIZE } } },
    paragraphStyles: [
      headingStyle("Heading1", "Heading 1", 32, 240, 0),
      headingStyle("Heading2", "Heading 2", 26, 200, 1),
      headingStyle("Heading3", "Heading 3", 24, 160, 2),
    ],
  },
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 260 } } } }],
    }],
  },
  sections: [{
    properties: {
      page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } },
    },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }),
    },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, process.argv[2] || "report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out, buf.length, "bytes");
});
