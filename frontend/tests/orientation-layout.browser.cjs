/* Run against the local production build with PLAYWRIGHT_CORE and CHROME_BIN if needed. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_CORE || "playwright-core");

const root = path.resolve(__dirname, "../..");
const examples = path.join(root, "examples/synthetic");
const sample = fs.readdirSync(examples).find(name => name.endsWith(".json"));
const annotation = JSON.parse(fs.readFileSync(path.join(examples, sample)));
const expected = Array.from(annotation.puzzle, Number);
const rotated = path.join(examples, "product-demo/rotated-left.png");
const evidence = process.env.UI_EVIDENCE_DIR || path.join(root, ".tools/ui-evidence-v1.1.1");
const viewports = [[1920,1080],[1440,900],[1366,768],[1280,800],[1024,768],[768,1024],[390,844]];
const liveWindow = process.env.HEADFUL === "1";
const base = "http://127.0.0.1:3000";
fs.mkdirSync(evidence, { recursive: true });

async function inspectLayout(page, orientation) {
  const issues = await page.evaluate(orientation => {
    const issues = [];
    const select = selector => document.querySelector(selector);
    const containsX = (outer, inner) => inner.left >= outer.left - 1 && inner.right <= outer.right + 1;
    const rect = element => element.getBoundingClientRect();
    if (document.documentElement.scrollWidth > window.innerWidth + 1) issues.push("page overflow");

    const board = select(".sudoku-board");
    if (board && Math.abs(rect(board).height - rect(board).width) > 1) issues.push("board not square");
    const layout = select(".smart-layout");
    if (layout) {
      for (const column of layout.children) {
        for (const item of column.querySelectorAll("button, img, h2, h3, p")) {
          if (item.getClientRects().length && !containsX(rect(column), rect(item))) {
            issues.push(`column overflow: ${item.textContent || item.alt}`);
          }
        }
      }
    }
    const work = select(".solver-studio") || select("main");
    for (const button of work?.querySelectorAll("button") || []) {
      if (!button.getClientRects().length || button.classList.contains("sudoku-cell")) continue;
      const bounds = rect(button);
      const walker = document.createTreeWalker(button, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        if (!walker.currentNode.textContent.trim()) continue;
        const range = document.createRange();
        range.selectNodeContents(walker.currentNode);
        for (const line of range.getClientRects()) {
          if (!containsX(bounds, line) || line.top < bounds.top - 1 || line.bottom > bounds.bottom + 1) {
            issues.push(`button label overflow: ${button.textContent.trim()}`);
          }
        }
      }
    }

    if (orientation) {
      const panel = select(".orientation-panel");
      const [left, right] = panel.querySelectorAll(".orientation-rotation > button");
      const rows = [...panel.querySelectorAll(":scope > button")].map(rect);
      const a = rect(left), b = rect(right);
      if (Math.abs(a.width - b.width) > 1 || Math.abs(a.height - b.height) > 1 ||
          Math.abs(a.top - b.top) > 1 || a.right > b.left) issues.push("rotation buttons differ or overlap");
      if (Math.abs(rows[0].width - rect(panel).width) > 1 ||
          Math.abs(rows[1].width - rect(panel).width) > 1 ||
          rows[0].top < a.bottom || rows[1].top < rows[0].bottom || rows[2].top < rows[1].bottom) {
        issues.push("orientation actions are not separate rows");
      }
      const image = panel.querySelector("img");
      if (image?.naturalWidth && Math.abs(rect(image).width / rect(image).height - image.naturalWidth / image.naturalHeight) > .02) {
        issues.push("preview aspect ratio changed");
      }
      if (!select(".studio-notice") || !containsX(rect(work), rect(select(".studio-notice")))) issues.push("missing status banner");
    }
    return issues;
  }, orientation);
  assert.deepEqual(issues, [], `layout at ${await page.evaluate(() => `${innerWidth}×${innerHeight}`)}`);
}

async function sweep(page, testOrientation) {
  if (liveWindow) return inspectLayout(page, testOrientation);
  for (const [width, height] of viewports) {
    await page.setViewportSize({ width, height });
    await inspectLayout(page, testOrientation);
  }
  await page.setViewportSize({ width: 1280, height: 800 });
}

async function testTheme(browser, theme) {
  const page = await browser.newPage({ viewport: liveWindow ? null : { width:1280, height:800 } });
  page.setDefaultTimeout(12000);
  const errors = [];
  let recognitionRequests = 0;
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => {
    if (new URL(request.url()).pathname === "/api/analyze") recognitionRequests++;
  });
  const button = name => page.getByRole("button", { name, exact:true });
  const heading = name => page.getByRole("heading", { name, exact:true });
  const post = route => page.waitForResponse(r => r.url().endsWith(route) && r.request().method() === "POST");
  const file = page.locator('input[type="file"]');
  const preview = page.getByAltText("Image preview in recognition orientation");
  const checked = page.getByRole("checkbox", { name:/checked all 81 cells/ });
  const confirm = button("Confirm direction & recognize");
  const waiting = page.getByText("Check image orientation, then confirm to start recognition. OCR has not started.");
  const shots = liveWindow ? `macbook-${theme}` : theme;
  async function capture(state) {
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await page.screenshot({path:path.join(evidence,`${shots}-${state}.png`),fullPage:!liveWindow});
  }
  await page.goto(base);
  if (theme === "light") await button("Switch to light theme").click();
  assert.equal(await page.locator(".app-shell").getAttribute("data-theme"), theme);
  if (liveWindow) console.log("MacBook CSS viewport", await page.evaluate(() => ({
    width:innerWidth, height:innerHeight, scale:visualViewport?.scale, devicePixelRatio,
    screenWidth:screen.width, screenHeight:screen.height,
  })));
  await button("Dashboard").click();
  await inspectLayout(page, false);
  await button("Solve Sudoku").click();
  assert.equal(await confirm.count(), 0);
  assert.ok(await button("Solve Puzzle").isDisabled());
  await sweep(page, false);
  await capture("01-empty");

  await file.setInputFiles(rotated);
  await preview.waitFor();
  await waiting.waitFor();
  assert.equal(recognitionRequests, 0);
  await sweep(page, true);
  await capture("02-orientation");
  if (liveWindow) {
    await page.locator(".solver-studio").evaluate(card => card.scrollIntoView({block:"start"}));
    await capture("02-orientation-workspace");
  }
  const rotationPreviews = [];
  for (const label of ["90° left", "90° right", "90° right"]) {
    const rotatedResponse = post("/api/orientation");
    await button(label).click();
    const response = await rotatedResponse;
    assert.equal(response.status(), 200);
    rotationPreviews.push(await response.body());
    await preview.waitFor();
  }
  assert.notDeepEqual(rotationPreviews[0], rotationPreviews[1]);
  assert.notDeepEqual(rotationPreviews[1], rotationPreviews[2]);
  await capture("03-rotated");
  assert.equal(recognitionRequests, 0);

  // The short delay makes the real pending state observable without replacing backend responses.
  const forward = async route => {
    await new Promise(resolve => setTimeout(resolve, 300));
    await route.continue();
  };
  await page.route("**/api/analyze", forward);
  const pending = post("/api/analyze");
  await confirm.click();
  await page.getByText(/Detecting the grid and reading digits/).waitFor();
  await capture("04-processing");
  const response = await pending;
  const result = await response.json();
  assert.equal(response.status(), 200, JSON.stringify(result));
  assert.deepEqual(result.recognition.board, expected);
  assert.equal(result.recognition.orientation.manual_rotation_degrees, 90);
  assert.ok(result.recognition.cells.some(cell => cell.ocr));
  await heading("Detected Sudoku Image").waitFor();
  assert.equal(await checked.isChecked(), false);
  assert.ok(await button("Solve Puzzle").isDisabled());
  await sweep(page, false);
  await capture("05-recognition");

  const ocrCell = result.recognition.cells.findIndex(cell => cell.ocr);
  const cells = page.getByRole("group", { name:"Editable Sudoku grid" }).getByRole("button");
  await cells.nth(ocrCell).click();
  await page.getByAltText(/Original cell R/).waitFor();
  await capture("06-cell-evidence");
  await checked.check();
  await cells.first().press("1");
  assert.equal(await checked.isChecked(), false);
  await cells.first().press(String(expected[0]));
  await checked.check();
  await capture("07-verified");
  const solved = post("/api/solve");
  await button("Solve Puzzle").click();
  assert.equal((await solved).status(), 200);
  await heading("Puzzle Solved!").waitFor();
  await capture("08-solved");
  await button("View Explanation").click();
  await heading("Why this choice?").waitFor();
  await page.getByText(/^Legal candidates:/).waitFor();
  await button("Next").click();
  await button("Previous").click();
  await inspectLayout(page, false);
  await capture("09-explanation");
  await button("Solutions").click();
  await heading("Solutions").waitFor();
  await button("About").click();
  await heading("About").waitFor();
  await capture("10-about");

  await button("Solve Sudoku").click();
  const chooser = page.waitForEvent("filechooser");
  await button("Change Image").click();
  await (await chooser).setFiles(rotated);
  await preview.waitFor();
  assert.equal(await checked.isChecked(), false);
  assert.equal(await heading("Detected Sudoku Image").count(), 0);
  await capture("11-change-image");
  const blank = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 512;
    const context = canvas.getContext("2d");
    context.fillStyle = "white";
    context.fillRect(0,0,512,512);
    return canvas.toDataURL().split(",")[1];
  });
  await file.setInputFiles({ name:"blank.png", mimeType:"image/png", buffer:Buffer.from(blank,"base64") });
  await preview.waitFor();
  const rejected = post("/api/analyze");
  await confirm.click();
  assert.equal((await rejected).status(), 422);
  await page.locator(".studio-notice[role=alert]").waitFor();
  assert.equal(await heading("Detected Sudoku Image").count(), 0);
  await capture("12-failure");
  await button("Remove image").click();
  await button("Try sample image").waitFor();
  await capture("13-remove-image");
  if (!liveWindow) {
    await page.setViewportSize({width:390,height:844});
    await file.setInputFiles(rotated);
    await preview.waitFor();
    await inspectLayout(page, true);
    await capture("14-mobile-orientation");
    await button("Remove image").click();
    await page.setViewportSize({width:1280,height:800});
  }
  await button("Classic").click();
  await button("Hard").click();
  await button("Check my game").click();
  await inspectLayout(page, false);
  await capture("15-classic");
  await page.getByRole("button",{name:"Settings",exact:true}).last().click();
  await page.getByRole("dialog",{name:"Settings"}).waitFor();
  await button("Done").click();
  assert.deepEqual(errors, []);
  await page.close();
  console.log(`${theme}: real rotation, OCR, rejection and solve completed. Geometry checks and screenshots saved.`);
}

(async () => {
  const browser = await chromium.launch({
    executablePath:process.env.CHROME_BIN || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless:!liveWindow,
    args:["--disable-gpu","--disable-background-networking","--disable-extensions", ...(liveWindow ? ["--start-maximized"] : [])],
  });
  try {
    await testTheme(browser, "dark");
    await testTheme(browser, "light");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
