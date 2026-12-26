import { expect, type Page, test } from "@playwright/test";

const SHOTS = process.env.SHOT_DIR;

async function shot(page: Page, name: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: false });
}

// The demo study's runs are DDA-PASEF: every isomer was fragmented in every run.
test("annotated MS/MS: spectra per isomer, labels, mirror, zoom, SVG and PDF", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => r.status() >= 400 && r.url().includes("/api/") && errors.push(`${r.status()} ${r.request().method()} ${r.url()}`));

  await page.goto("/?token=e2e");
  // Record exported files instead of downloading them.
  await page.evaluate(() => {
    const w = window as unknown as { exports: { type: string; size: number; text?: string }[] };
    w.exports = [];
    const orig = URL.createObjectURL.bind(URL);
    URL.createObjectURL = (b: Blob | MediaSource) => {
      const blob = b as Blob;
      const rec: { type: string; size: number; text?: string } = { type: blob.type, size: blob.size };
      w.exports.push(rec);
      if (blob.type === "image/svg+xml") void blob.text().then((t) => (rec.text = t));
      // The PDF's bytes as Latin-1 text, to read its (uncompressed) text operators.
      if (blob.type === "application/pdf") void blob.arrayBuffer().then((buf) => (rec.text = new TextDecoder("latin1").decode(buf)));
      return orig(blob);
    };
  });
  // A spectrum without RT (caption "RT – min") from a run whose name needs the Symbol font
  // (Δ, ≥) or has no PDF glyph at all (⁺): none of it may garble the PDF's text.
  await page.route("**/api/msms/annotate", async (route) => {
    const res = await route.fetch();
    const body = await res.json();
    await route.fulfill({ response: res, json: { ...body, rt: null, replicate: `${body.replicate} Δ≥⁺` } });
  });
  await page.getByRole("button", { name: /^Project/ }).click();
  await page.getByRole("button", { name: "Pick peaks", exact: true }).click();
  await expect(page.locator(".tree-dot-all").first()).toBeVisible({ timeout: 45_000 });

  const tree = page.getByRole("tree", { name: "Targets" });
  await tree.getByRole("treeitem").filter({ hasText: /^VYPD\[isoAsp\]GAGVK/ }).first().click();
  await page.locator(".dv-tab").filter({ hasText: "MS/MS" }).click();
  const pane = page.getByRole("tabpanel", { name: "MS/MS" });

  // ---- the isomer's spectra in this run; the most intense clean one is shown
  const list = pane.getByRole("table", { name: "MS/MS spectra" });
  await expect(list.locator("tbody tr").first()).toBeVisible();
  await expect(list.locator("tr.sel")).toContainText("isoAsp");
  const figure = pane.getByRole("img", { name: /Annotated MS\/MS spectrum of VYPD\[isoAsp\]GAGVK/ });
  await expect(figure).toBeVisible();
  await expect(figure).toContainText("8/8 cleavages");
  const labels = figure.locator(".labels text");
  expect(await labels.count()).toBeGreaterThan(8);
  await expect(figure.locator(".ladder text").filter({ hasText: /^D$/ })).toHaveCount(1);
  await shot(page, "msms-1-annotated");

  // Every run, with the isomer each spectrum belongs to.
  await pane.getByRole("checkbox", { name: "All replicates" }).check();
  expect(await list.locator("tbody tr").count()).toBeGreaterThan(20);
  await expect(list.locator("tbody tr").filter({ hasText: "Stre_3" }).filter({ hasText: "Asp" }).first()).toBeVisible();

  // ---- a-ions too: the request changes and the legend gains the series
  const annotated = page.waitForResponse((r) => r.url().endsWith("/api/msms/annotate") && r.request().postDataJSON().ion_types.includes("a"));
  await pane.getByRole("toolbar", { name: "Annotation" }).getByRole("button", { name: "a", exact: true }).click();
  expect((await annotated).status()).toBe(200);

  // ---- mirror against the Asp spectrum of the same run
  await pane.getByLabel("Mirror").selectOption({ label: "Asp spectrum" });
  await expect(figure).toContainText("VYPDGAGVK · Cont_1");
  await expect(figure.locator(".labels text").filter({ hasText: /^y\d/ }).first()).toBeVisible();
  await shot(page, "msms-2-mirror");

  // ---- drag to zoom; reset shows everything again
  const sticks = await figure.locator(".sticks line").count();
  const box = (await figure.boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.25, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.45, box.y + box.height * 0.5, { steps: 5 });
  await page.mouse.up();
  await expect(pane.getByRole("button", { name: "Reset zoom" })).toBeEnabled();
  expect(await figure.locator(".sticks line").count()).toBeLessThan(sticks);
  await pane.getByRole("button", { name: "Reset zoom" }).click();
  await expect(figure.locator(".sticks line")).toHaveCount(sticks);

  // ---- export: a standalone SVG and a vector PDF
  await pane.getByRole("button", { name: "SVG" }).click();
  await pane.getByRole("button", { name: "PDF" }).click();
  await expect.poll(() => page.evaluate(() => (window as unknown as { exports: { type: string; size: number }[] }).exports.map((e) => e.type)), { timeout: 20_000 })
    .toEqual(["image/svg+xml", "application/pdf"]);
  const [svg, pdf] = await page.evaluate(() => (window as unknown as { exports: { type: string; size: number; text?: string }[] }).exports);
  expect(svg.text).toMatch(/^<\?xml[\s\S]*<svg[\s\S]*VYPD\[isoAsp\]GAGVK/);
  expect(svg.text).not.toContain("var(--");
  expect(pdf.size).toBeGreaterThan(5000);
  // Every drawn string is one byte per character (a non-Latin-1 one used to turn the whole line
  // into two-byte garbage); the caption's "–" and the run's "Δ≥" are set in Symbol, "⁺" as "+".
  const shown = [...(pdf.text ?? "").matchAll(/\(((?:\\.|[^\\)])*)\)\s*Tj/g)].map((m) => m[1]);
  expect(shown.filter((t) => t.includes("\u0000"))).toEqual([]);
  expect(shown).toContain(" min · 1/K0 0.771 · CE 30 eV");
  expect(shown.filter((t) => /^m\/z [\d.]+ \\\(2\+\\\) · \S+ $/.test(t))).toHaveLength(1);
  expect(shown).toEqual(expect.arrayContaining(["D\u00b3", "-"]));
  expect(pdf.text).toContain("/BaseFont /Symbol");

  expect(errors).toEqual([]);
});
