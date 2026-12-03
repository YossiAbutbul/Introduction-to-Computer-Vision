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

// task 2
const arch = readJson("task2_arch", "summary.json");
const stages = (() => {
  const lines = fs.readFileSync(path.join(OUT, "task2_arch", "stages.csv"), "utf8").trim().split(/\r?\n/);
  const head = lines[0].split(",");
  return lines.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], v])));
})();
const cmp = readJson("task2_compare", "compare.json");
const CNN = cmp["my CNN"], FULL = cmp["MobileNetV2 fine-tuned"], HEAD = cmp["MobileNetV2 head only"];
const T2_EPOCHS = FULL.epochs;
const T23_WIDTHS = [2.4, 1.6, 2.0, 2.0];   // both tables of 2.3 have the same width
const errors = (m) => m.confusion_matrix[0][1] + m.confusion_matrix[1][0];
const minutes = (m) => f(m.train_time_s / 60, 1) + " דקות";

// task 3
const t3 = readJson("task3_binary", "metrics.json");
const t3h = readJson("task3_binary", "history.json");
const t3i = readJson("task3_imagenet", "metrics.json");
const t3ih = readJson("task3_imagenet", "history.json");
const t3names = fs.readFileSync(path.join(OUT, "task3_binary", "per_class.csv"), "utf8").trim().split(/\r?\n/)
  .slice(1).map((l) => l.split(",")[0]);
const isCat = (name) => name[0] === name[0].toUpperCase();   // cat breeds start with a capital letter
// all mistakes, and mistakes between a cat breed and a dog breed
const countErrors = (task) => {
  const cm = fs.readFileSync(path.join(OUT, task, "confusion.csv"), "utf8").trim().split(/\r?\n/)
    .map((l) => l.split(",").map(Number));
  let err = 0, cross = 0;
  cm.forEach((row, i) => row.forEach((v, j) => {
    if (i !== j) { err += v; if (isCat(t3names[i]) !== isCat(t3names[j])) cross += v; }
  }));
  return [err, cross];
};
const [t3err, t3cross] = countErrors("task3_binary");
const [, t3icross] = countErrors("task3_imagenet");
const sp = (n) => n.replace(/_/g, " ");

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

function li(content, level = 0) {
  return new Paragraph({
    bidirectional: true,
    numbering: { reference: "bullets", level },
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
  li("הרצתי הכל ב-Kaggle על GPU מסוג " + t1.gpu + ", כך שכל זמני האימון נמדדו על אותה מכונה. המחברת להרצה היא kaggle_run.ipynb."),
  li("הפונקציות המשותפות נמצאות ב-utils: טעינת הנתונים (data.py), המודל (models.py), לולאת האימון (train.py), המדדים והגרפים."),
  table(["קובץ", "משימה"], [
    ["task0_data.py", "הכנת הנתונים"],
    ["task1_cnn.py", "1.1"],
    ["task1_overfit.py", "1.2"],
    ["task2_arch.py", "2.1"],
    ["task2_transfer.py", "2.2"],
    ["task2_compare.py", "2.3"],
    ["task3_breeds.py", "3"],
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
  li("עד בערך epoch 35 יש בולידציה קפיצות חדות, הגדולה שבהן ב-epoch " + spikeEpoch(t1h) + ". אני חושב שזה בגלל שה-learning rate עדיין גבוה והרשת משתנה הרבה בין epoch ל-epoch, ו-BatchNorm בבדיקה משתמש בממוצעים שנאספו באימון ועוד לא התייצבו. לא בדקתי את זה. כשה-learning rate קטן העקומה מתייצבת."),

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
  li("ה-loss בולידציה עולה הרבה גם כשה-accuracy כמעט לא משתנה, כי הרשת נהיית בטוחה מאוד גם בתשובות השגויות."),

  label("4. איך אפשר לצמצם את ה-overfitting"),
  li("יותר תמונות אימון. אותה רשת עם " + int(nTrain) + " תמונות ב-1.1 הגיעה ל-" + pct(t1h.val_acc[t1h.best_epoch - 1]) + " בולידציה."),
  li("augmentation, dropout ו-weight decay (מה שביטלתי)."),
  li("early stopping: לקחת את המשקלות מה-epoch עם ה-loss הנמוך בולידציה."),
  li("learning rate שיורד במהלך האימון, או רשת קטנה יותר."),
  li("להתחיל ממשקלות של רשת שאומנה מראש, כלומר transfer learning. זה מה שנעשה במשימה 2."),
);

// ---------------------------------------------------------------- task 2

const xs = (s) => s.replace(/x/g, "×");
add(
  pageBreak(),
  heading("משימה 2 - Transfer Learning", HeadingLevel.HEADING_1),

  heading("2.1 בחירת ארכיטקטורה", HeadingLevel.HEADING_2),
  li("בחרתי ב-MobileNetV2 של torchvision עם המשקלות IMAGENET1K_V1. אחרי החלפת ראש הסיווג יש לה " + int(arch.params_finetuned) + " פרמטרים, קרוב לרשת שלי עם " + int(arch.params_my_cnn) + "."),
  li("הבלוק הבסיסי נקרא inverted residual, ויש בו שלוש שכבות:"),
  li("קונבולוציה 1×1 שמרחיבה את מספר הערוצים פי t.", 1),
  li("קונבולוציה 3×3 מסוג depthwise, שעובדת על כל ערוץ בנפרד.", 1),
  li("קונבולוציה 1×1 שמצמצמת חזרה את מספר הערוצים, בלי ReLU אחריה.", 1),
  li("כשה-stride הוא 1 ומספר הערוצים לא משתנה, יש חיבור מעקף כמו ב-ResNet."),
  li("את הטבלה הוצאתי מהרשת עצמה: העברתי תמונה של 224×224 ושמרתי את גודל הפלט של כל בלוק."),
  table(["בלוקים", "סוג", "t", "stride", "גודל הפלט", "פרמטרים"],
    stages.map((r) => [r.blocks, r.type === "inverted residual" ? r.n + " inverted residual" : xs(r.type),
      r.t || "-", r.stride, xs(r.out), int(r.params)]),
    [0.9, 2.0, 0.5, 0.7, 1.4, 1.1]),
  para("כך ש-t הוא פקטור ההרחבה של הבלוק."),
  label("1. שלבי הקונבולוציה העיקריים"),
  li("conv 3×3 בהתחלה, אחריו 17 בלוקי inverted residual בשבעה שלבים (16, 24, 32, 64, 96, 160 ו-320 ערוצים), ובסוף conv 1×1 ל-1280 ערוצים."),
  label("2. פעולות downsampling"),
  li("אין pooling באמצע הרשת. ההקטנה נעשית בקונבולוציות עם stride 2 בבלוקים " + arch.downsampling_blocks.join(", ") + ". בכל אחד מהם הגודל יורד בחצי: מ-224 ל-112, 56, 28, 14 ובסוף 7."),
  label("3. ראש הסיווג"),
  li("global average pooling, אחריו Dropout עם p=0.2 ושכבה לינארית מ-1280 ל-1000 מחלקות של ImageNet. לשכבה הזו לבד יש " + int(arch.params_classifier) + " פרמטרים, יותר משליש מכל הרשת."),
  li("לסיווג חתול/כלב החלפתי אותה בשכבה לינארית מ-1280 ל-1, כמו ברשת שלי."),
  label("4. ממדי מפת המאפיינים האחרונה"),
  li(xs(arch.last_feature_map) + " לפני ה-pooling."),
  label("5. מספר הפרמטרים"),
  li(int(arch.params_total) + " ברשת המקורית: " + int(arch.params_features) + " בחלק הקונבולוציה ו-" + int(arch.params_classifier) + " בראש. עם הראש החדש: " + int(arch.params_finetuned) + "."),

  pageBreak(),
  heading("2.2 התאמת המודל", HeadingLevel.HEADING_2),
  li("עשיתי שתי ריצות, עם אותם נתונים, augmentation ו-batch size של 64 כמו ב-1.1:"),
  table(["", "רק הראש", "כל הרשת"], [
    ["שכבות שמתאמנות", "השכבה האחרונה בלבד", "כל השכבות"],
    ["פרמטרים שמתאמנים", int(HEAD.params_trained), int(FULL.params_trained)],
    ["learning rate", "0.001", "0.001 לראש, 0.0001 לשאר"],
    ["weight decay", "0.01", "0.01"],
    ["epochs", String(T2_EPOCHS), String(T2_EPOCHS)],
  ], [2.2, 2.0, 2.6]),
  para(""),
  li("בשתיהן AdamW ו-learning rate שיורד ב-cosine. כמו ב-1.1, המשקלות שנבחרו הם מה-epoch עם ה-loss הנמוך בולידציה."),
  li("לשכבות שכבר אומנו נתתי learning rate קטן פי 10, כדי לא להרוס את מה שהן למדו על ImageNet."),
  li("כשהרשת קפואה, גם שכבות ה-BatchNorm שלה לא מתעדכנות, כך שהממוצעים שהן שמרו מ-ImageNet נשארים כמו שהם."),
  li("הסתפקתי ב-" + T2_EPOCHS + " epochs במקום 50 כי הרשת מתחילה ממשקלות טובים ומתכנסת מהר. בפועל ה-epoch הטוב ביותר בולידציה היה " + FULL.best_epoch + " בריצה המלאה."),
  images(["task2_full/curves.png"], 620),
  caption("איור " + figNo() + ": עקומות ה-loss וה-accuracy של MobileNetV2 כשכל הרשת מתאמנת."),

  heading("2.3 השוואה לרשת שלי", HeadingLevel.HEADING_2),
  images(["task2_compare/roc.png", "task2_compare/pr.png"], 300),
  caption("איור " + figNo() + ": משמאל עקומות ROC ומימין עקומות Precision-Recall של שלושת המודלים על ה-test."),
  table(["מדד", "הרשת שלי", "MobileNetV2 כל הרשת", "MobileNetV2 רק הראש"], [
    ["Accuracy", pct(CNN.accuracy, 2), pct(FULL.accuracy, 2), pct(HEAD.accuracy, 2)],
    ["Precision", pct(CNN.precision, 2), pct(FULL.precision, 2), pct(HEAD.precision, 2)],
    ["Recall", pct(CNN.recall, 2), pct(FULL.recall, 2), pct(HEAD.recall, 2)],
    ["F1", f(CNN.f1, 4), f(FULL.f1, 4), f(HEAD.f1, 4)],
    ["ROC-AUC", f(CNN.roc_auc, 4), f(FULL.roc_auc, 4), f(HEAD.roc_auc, 4)],
    ["Average Precision", f(CNN.average_precision, 4), f(FULL.average_precision, 4), f(HEAD.average_precision, 4)],
    ["טעויות מתוך " + int(t1.n_test), String(errors(CNN)), String(errors(FULL)), String(errors(HEAD))],
  ], T23_WIDTHS),
  para(""),
  table(["מה נמדד", "הרשת שלי", "MobileNetV2 כל הרשת", "MobileNetV2 רק הראש"], [
    ["פרמטרים", int(CNN.params), int(FULL.params), int(HEAD.params)],
    ["FLOPs לתמונה", f(CNN.flops / 1e9, 2) + " G", f(FULL.flops / 1e9, 2) + " G", f(HEAD.flops / 1e9, 2) + " G"],
    ["epochs", String(CNN.epochs), String(FULL.epochs), String(HEAD.epochs)],
    ["זמן אימון", minutes(CNN), minutes(FULL), minutes(HEAD)],
    ["זמן ממוצע ל-epoch", f(CNN.mean_epoch_s, 1) + " שניות", f(FULL.mean_epoch_s, 1) + " שניות", f(HEAD.mean_epoch_s, 1) + " שניות"],
    ["זיכרון GPU מקסימלי", f(CNN.peak_gpu_mem_mb, 0) + " MB", f(FULL.peak_gpu_mem_mb, 0) + " MB", f(HEAD.peak_gpu_mem_mb, 0) + " MB"],
    ["ולידציה אחרי epoch 1", pct(CNN.val_acc_epoch1), pct(FULL.val_acc_epoch1), pct(HEAD.val_acc_epoch1)],
    ["epoch ראשון עם 94%", String(CNN.first_epoch_val_acc_94), String(FULL.first_epoch_val_acc_94), String(HEAD.first_epoch_val_acc_94)],
  ], T23_WIDTHS),
  para(""),
  images(["task2_compare/convergence.png"], 620),
  caption("איור " + figNo() + ": ה-loss וה-accuracy של שלושת המודלים. קו מלא הוא ולידציה, קו מקווקו הוא אימון."),

  label("1. ביצועי הרשת שאומנה מראש לעומת הרשת שלי"),
  li("MobileNetV2 טובה יותר בכל המדדים: accuracy של " + pct(FULL.accuracy, 2) + " מול " + pct(CNN.accuracy, 2) + ", ו-" + errors(FULL) + " טעויות על ה-test במקום " + errors(CNN) + "."),
  li("גם כשמאמנים רק את הראש, " + int(HEAD.params_trained) + " פרמטרים, מתקבל " + pct(HEAD.accuracy, 2) + "."),

  label("2. האם הרשת שאומנה מראש התכנסה מהר יותר"),
  li("כן, הרבה יותר. אחרי epoch אחד ה-accuracy בולידציה כבר " + pct(FULL.val_acc_epoch1) + ", ואצל הרשת שלי " + pct(CNN.val_acc_epoch1) + ". הרשת שלי הגיעה ל-94% רק ב-epoch " + CNN.first_epoch_val_acc_94 + "."),
  li("גם זמן האימון קצר יותר: " + minutes(FULL) + " מול " + minutes(CNN) + ". זה מכיוון שצריך פחות epochs, כי זמן ה-epoch כמעט זהה."),

  label("3. האם ROC ו-PR הראו הבדלים שלא רואים ב-accuracy"),
  li("ההבדל בין הרשת שלי ל-MobileNetV2 רואים כבר ב-accuracy. העקומות מראות שהוא לא תלוי בסף: ה-AUC הוא " + f(CNN.roc_auc, 4) + " מול " + f(FULL.roc_auc, 4) + ", כלומר MobileNetV2 כמעט תמיד נותנת לכלב ציון גבוה יותר מאשר לחתול."),
  li("בין שתי הריצות של MobileNetV2 ה-accuracy שונה, " + pct(HEAD.accuracy, 2) + " ו-" + pct(FULL.accuracy, 2) + ", אבל ה-AUC כמעט זהה. אני חושב שרוב ההבדל הוא בסף 0.5: בריצה של רק הראש " + HEAD.confusion_matrix[0][1] + " חתולים נקראו כלב, ובריצה המלאה רק " + FULL.confusion_matrix[0][1] + ", והסדר של הציונים כמעט אותו דבר. את זה רואים רק בעקומות."),
  li("ה-AP קרוב ל-1 בכל המודלים, גם כי רוב התמונות הן כלבים. לכן עקומת ה-PR פחות מבדילה כאן בין המודלים מעקומת ה-ROC."),

  label("4. ההבדל במורכבות החישובית"),
  li("ל-MobileNetV2 יש פחות פרמטרים, " + int(FULL.params) + " מול " + int(CNN.params) + ", וכמעט חצי FLOPs: " + f(FULL.flops / 1e9, 2) + "G מול " + f(CNN.flops / 1e9, 2) + "G. הסיבה היא קונבולוציות depthwise: כל פילטר 3×3 עובד על ערוץ אחד, ולא על כל הערוצים כמו אצלי."),
  li("לעומת זאת באימון של כל הרשת היא צרכה פי " + f(FULL.peak_gpu_mem_mb / CNN.peak_gpu_mem_mb, 1) + " זיכרון GPU: " + f(FULL.peak_gpu_mem_mb, 0) + " MB מול " + f(CNN.peak_gpu_mem_mb, 0) + " MB. באימון צריך לשמור את הפלט של כל שכבה בשביל ה-backpropagation, ובגלל ההרחבה פי 6 בכל בלוק הפלטים של MobileNetV2 גדולים. ספרתי אותם: לתמונה אחת כל השכבות שלה מוציאות " + f(arch.layer_outputs_finetuned / 1e6, 1) + " מיליון מספרים, ואצלי " + f(arch.layer_outputs_my_cnn / 1e6, 1) + " מיליון, פי " + f(arch.layer_outputs_finetuned / arch.layer_outputs_my_cnn, 1) + ". זה קרוב ליחס בזיכרון."),
  li("כשמאמנים רק את הראש לא צריך לשמור את הפלטים של השכבות הקפואות, והזיכרון יורד ל-" + f(HEAD.peak_gpu_mem_mb, 0) + " MB."),
  li("זמן ה-epoch כמעט זהה בכל המודלים, למרות ההבדל ב-FLOPs. כנראה קריאת התמונות היא מה שקובע כאן את הזמן."),

  label("5. יתרונות וחסרונות של רשת שאומנה מראש"),
  li("יתרונות: דיוק גבוה יותר, התכנסות מהירה, צריך מעט נתונים ומעט epochs, ופחות overfitting."),
  li("חסרונות: הארכיטקטורה והקלט קבועים, כולל גודל התמונה והנרמול של ImageNet. אימון של כל הרשת יכול לדרוש יותר זיכרון. והתועלת תלויה בכמה המשימה דומה ל-ImageNet. אצלנו הדמיון גדול, כי ב-ImageNet יש הרבה גזעי כלבים וחתולים, ובתחום שונה מאוד, כמו תמונות רפואיות, אני מצפה ליתרון קטן יותר."),

  label("6. למה מאפיינים מ-ImageNet עוזרים לסווג חתולים וכלבים"),
  li("השכבות הראשונות לומדות דברים כלליים כמו קצוות, צבעים ומרקמים, שמתאימים לכל תמונה."),
  li("השכבות העמוקות לומדות חלקים כמו עיניים, אוזניים, אף ופרווה. ב-ImageNet יש כ-120 גזעי כלבים וכמה סוגי חתולים, אז הרשת כבר למדה בדיוק את ההבדלים שצריך כאן."),
  li("רואים את זה בריצה של רק הראש: שכבה לינארית אחת מעל המאפיינים הקפואים מספיקה ל-" + pct(HEAD.accuracy, 2) + "."),
);

// ---------------------------------------------------------------- task 3

const P1 = t3.phase1_epochs, EP3 = t3.epochs;
const lastI = EP3 - 1;
add(
  pageBreak(),
  heading("משימה 3 - סיווג לסוגי חתולים וכלבים", HeadingLevel.HEADING_1),

  heading("3.1 התאמת המודל", HeadingLevel.HEADING_2),
  li("לקחתי את MobileNetV2 שאימנתי במשימה 2.2 לחתול/כלב והחלפתי רק את השכבה האחרונה: במקום פלט אחד יש 37 פלטים, אחד לכל גזע. שאר הרשת לא השתנתה."),
  li("ה-loss הוא Cross-Entropy, כי יש יותר משתי מחלקות. את ה-augmentation, ה-batch size והחלוקה השארתי כמו קודם."),
  li("אימנתי בשני שלבים:"),
  li(P1 + " epochs שבהם רק השכבה האחרונה לומדת ושאר הרשת קפואה, עם learning rate של 0.001.", 1),
  li((EP3 - P1) + " epochs שבהם כל הרשת לומדת: 0.001 לשכבה האחרונה ו-0.0001 לשאר, וה-learning rate יורד בהדרגה.", 1),
  li("הקפאתי בהתחלה כי השכבה החדשה מתחילה ממשקלות אקראיים. אם כל הרשת הייתה לומדת מההתחלה, הטעויות הגדולות של השכבה החדשה היו משנות גם את המשקלות הטובים של שאר הרשת."),
  li("בחרתי את ה-epoch עם ה-loss הכי נמוך בולידציה, epoch " + t3.best_epoch + "."),
  li("הרצתי את אותו אימון גם כשמתחילים ממשקלות ImageNet, בלי שלב החתול/כלב, כדי לבדוק אם השלב הזה עוזר."),

  heading("3.2 הערכת ביצועי הסיווג", HeadingLevel.HEADING_2),
  images(["task3_binary/curves.png"], 620),
  caption("איור " + figNo() + ": עקומות ה-loss וה-accuracy באימון ובולידציה. הקו המנוקד, אחרי epoch " + P1 + ", הוא המקום שבו שאר הרשת מתחילה ללמוד."),
  table(["מדד", "macro", "micro"], [
    ["Accuracy", pct(t3.accuracy, 2), pct(t3.accuracy, 2)],
    ["Precision", pct(t3.precision_macro, 2), pct(t3.precision_micro, 2)],
    ["Recall", pct(t3.recall_macro, 2), pct(t3.recall_micro, 2)],
    ["F1", f(t3.f1_macro, 4), f(t3.f1_micro, 4)],
    ["ROC-AUC one-vs-rest", f(t3.roc_auc_macro, 4), f(t3.roc_auc_micro, 4)],
    ["Average Precision one-vs-rest", f(t3.ap_macro, 4), f(t3.ap_micro, 4)],
  ], [2.8, 1.4, 1.4]),
  para(""),
  li("ב-macro מחשבים את המדד לכל גזע ולוקחים ממוצע, וב-micro סופרים את כל התמונות ביחד. כשלכל תמונה יש תווית אחת, Precision, Recall ו-F1 ב-micro יוצאים שווים ל-accuracy."),
  li("את ROC-AUC ו-AP חישבתי מההסתברויות של ה-softmax: כל גזע בתורו הוא המחלקה החיובית וכל השאר שלילית."),
  li("על ה-test היו " + t3err + " טעויות מתוך " + int(t3.n_test) + "."),
  images(["task3_binary/confusion.png"], 620),
  caption("איור " + figNo() + ": מטריצת הבלבול על ה-test. הצבע הוא החלק של כל גזע שסווג לכל עמודה, והמספרים האדומים הם הטעויות. גזעי החתולים מתחילים באות גדולה."),
  label("חמשת הגזעים עם ה-F1 הנמוך ביותר"),
  table(["גזע", "Precision", "Recall", "F1", "תמונות ב-test"],
    t3.lowest_f1.map((c) => [sp(c.class), pct(c.precision), pct(c.recall), f(c.f1, 3), String(c.n_test)]),
    [2.8, 1.2, 1.2, 1.0, 1.3]),
  para(""),
  table(["", "ערך"], [
    ["זמן אימון של " + EP3 + " epochs, כולל ולידציה", f(t3.train_time_s / 60, 1) + " דקות"],
    ["זיכרון GPU מקסימלי", f(t3.peak_gpu_mem_mb, 0) + " MB"],
  ], [3.6, 1.6]),
  para(""),
  images(["task3_binary/mistakes.png"], 620),
  caption("איור " + figNo() + ": 12 הטעויות שבהן הרשת הייתה הכי בטוחה. מעל כל תמונה הגזע האמיתי, הגזע שנחזה וההסתברות שהרשת נתנה לו."),

  heading("השוואה: התחלה מחתול/כלב או מ-ImageNet", HeadingLevel.HEADING_2),
  table(["", "מהמשקלות של חתול/כלב", "ממשקלות ImageNet"], [
    ["Accuracy על ה-test", pct(t3.accuracy, 2), pct(t3i.accuracy, 2)],
    ["F1 macro", f(t3.f1_macro, 4), f(t3i.f1_macro, 4)],
    ["ROC-AUC macro", f(t3.roc_auc_macro, 4), f(t3i.roc_auc_macro, 4)],
    ["AP macro", f(t3.ap_macro, 4), f(t3i.ap_macro, 4)],
    ["ולידציה אחרי epoch 1", pct(t3.val_acc_epoch1), pct(t3i.val_acc_epoch1)],
    ["ולידציה בסוף שלב 1", pct(t3h.val_acc[P1 - 1]), pct(t3ih.val_acc[P1 - 1])],
    ["epoch שנבחר", String(t3.best_epoch), String(t3i.best_epoch)],
  ], [2.6, 2.2, 2.0]),
  para(""),
  images(["task3_compare/start_compare.png"], 620),
  caption("איור " + figNo() + ": ה-loss וה-accuracy בולידציה בשתי נקודות ההתחלה. הקו המנוקד, אחרי epoch " + P1 + ", הוא המקום שבו שאר הרשת מתחילה ללמוד."),
  li("בסוף שתי ההתחלות מגיעות כמעט לאותה תוצאה. בשלב הראשון, כששאר הרשת קפואה, ההתחלה מ-ImageNet טובה הרבה יותר."),
);

const conf = t3.most_confused;
const pairTxt = (c) => sp(c.true) + " שסווג כ-" + sp(c.pred) + ": " + c.count + " פעמים";
add(
  heading("שאלות", HeadingLevel.HEADING_2),

  label("1. רמת הקושי לעומת הסיווג הבינארי"),
  li("הסיווג ל-37 גזעים קשה הרבה יותר: accuracy של " + pct(t3.accuracy, 1) + " מול " + pct(FULL.accuracy, 1) + " בחתול/כלב, ו-" + t3err + " טעויות במקום " + errors(FULL) + ", עם אותה רשת."),
  li("ניחוש אקראי נותן כאן בערך 2.7%, ובבינארי 50%. ההבדלים בין גזעים קטנים בהרבה מההבדל בין חתול לכלב, ולכל גזע יש רק כ-80 תמונות אימון, לעומת כ-1000 חתולים וכ-2000 כלבים."),

  label("2. בין אילו גזעים נצפו הכי הרבה טעויות"),
  ...conf.slice(0, 5).map((c) => li(pairTxt(c))),
  li("רק " + t3cross + " מתוך " + t3err + " הטעויות הן בין חתול לכלב. כמעט כל הטעויות הן בין גזע לגזע מאותו מין."),

  label("3. מאפיינים חזותיים משותפים שמסבירים את הטעויות"),
  li("american pit bull terrier, staffordshire bull terrier ו-american bulldog: שלושתם כלבים שריריים עם פרווה קצרה וראש גדול ועגול, והרבה מהם לבנים או חומים. בתמונות של הטעויות קשה להבדיל ביניהם גם כשמסתכלים בעין."),
  li("Birman ו-Ragdoll: שני חתולים פרוותיים ובהירים, עם פנים כהות ועיניים כחולות. הם נראים כמעט אותו דבר."),
  li("Egyptian Mau, Bengal ו-Maine Coon: חתולים עם כתמים או פסים על הפרווה, בצבעים דומים של חום ואפור."),
  li("basset hound ו-beagle: לשניהם אותם צבעים, לבן, חום ושחור, ואוזניים ארוכות שנופלות למטה. ל-basset hound יש רגליים קצרות מאוד, אבל כשרואים בתמונה רק את הפנים אי אפשר לדעת את זה."),
  li("בכל 12 הטעויות באיור הרשת הייתה בטוחה כמעט ב-100% בתשובה הלא נכונה."),

  label("4. ההבדל בעקומות הלמידה בין הסיווג הבינארי ל-37 מחלקות"),
  li("בבינארי ה-accuracy בולידציה היה " + pct(FULL.val_acc_epoch1) + " כבר אחרי epoch אחד. כאן הוא התחיל ב-" + pct(t3.val_acc_epoch1) + " ועלה לאט עד " + pct(t3.best_val_acc) + "."),
  li("רואים קפיצה ברורה בתחילת השלב השני, כששאר הרשת מתחילה ללמוד: השכבה האחרונה לבד לא מספיקה, וצריך לשנות גם את המאפיינים."),
  li("הפער בין האימון לולידציה גדול יותר: בסוף " + pct(t3h.train_acc[lastI]) + " באימון מול " + pct(t3h.val_acc[lastI]) + " בולידציה, לעומת פער של פחות מאחוז בבינארי. עם כ-80 תמונות לגזע יש כאן קצת overfitting."),

  label("5. איך מאפיינים מהסיווג הבינארי עשויים לעזור בהבחנה בין גזעים"),
  li("בניסוי זה לא עזר: ההתחלה ממשקלות חתול/כלב הגיעה ל-" + pct(t3.accuracy, 2) + " וההתחלה ישר מ-ImageNet ל-" + pct(t3i.accuracy, 2) + ", כמעט אותו דבר."),
  li("בשלב הראשון, כששאר הרשת קפואה, ההתחלה מחתול/כלב הייתה אפילו גרועה יותר: " + pct(t3h.val_acc[P1 - 1]) + " מול " + pct(t3ih.val_acc[P1 - 1]) + " בולידציה. אני חושב שבאימון לחתול/כלב הרשת למדה להתעלם מההבדלים בין גזעים של אותו מין, כי הם לא עזרו לה, ולכן המאפיינים הקפואים פחות מתאימים לגזעים. אחרי שכל הרשת התחילה ללמוד הפער נעלם."),
  li("מה שכן נשאר מהסיווג הבינארי הוא ההפרדה בין חתול לכלב: רק " + t3cross + " טעויות הן בין המינים. אבל גם בהתחלה מ-ImageNet היו רק " + t3icross + " טעויות כאלה, כך שאת זה ImageNet כבר נותנת לבד."),

  label("6. אילו מאפיינים נוספים הרשת צריכה ללמוד"),
  li("פרטים קטנים בפנים: צורת האוזניים והגודל שלהן, כמה ארוך ורחב האף, וצורת העיניים."),
  li("איך הפרווה נראית: ארוכה או קצרה, חלקה או מתולתלת, ואם יש עליה כתמים או פסים. אצל חתולים כמו Birman ו-Ragdoll ההבדל הוא בפרטים קטנים כאלה."),
  li("צורת הגוף, למשל כמה ארוכות הרגליים ביחס לגוף. זה מה שמבדיל בין basset hound ל-beagle."),
  li("הפרטים האלה קטנים, ובתמונה של 224×224 הם תופסים מעט פיקסלים. אני חושב שתמונות גדולות יותר ויותר תמונות לכל גזע היו עוזרים, וגם augmentation שלא חותך את הראש מהתמונה."),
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
      // three levels, so Tab in Word can indent a bullet
      levels: ["•", "◦", "▪"].map((text, level) => ({ level, format: LevelFormat.BULLET, text,
        alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360 + 360 * level, hanging: 260 } } } })),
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
