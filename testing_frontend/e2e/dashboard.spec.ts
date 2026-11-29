import { expect, test } from '@playwright/test';

test('real ingestion, graph export, route, and upload', async ({ page, request }) => {
  await page.goto('/');
  await expect(page.getByText('Backend connected')).toBeVisible();
  await page.getByRole('button', { name: 'Load simple demo' }).click();
  await expect(page.getByText('You have arrived at EXIT.')).toBeVisible({ timeout: 35_000 });
  await expect(page.getByLabel('Interactive floor plan')).toBeVisible();
  await expect(page.getByText('unavailable (px only)')).toBeVisible();
  await page.getByRole('button', { name: 'OCR', exact: true }).click();
  await expect(page.getByText(/101 · \d+% · contained/)).toBeVisible();
  const exportResponse = page.waitForResponse(res => res.url().endsWith('/graph'));
  await page.getByRole('button', { name: 'Check graph export' }).click();
  const response = await exportResponse;
  expect(response.status()).toBe(200);
  const payload = await response.json();
  expect(Object.keys(payload).sort()).toEqual(['building', 'floors', 'version']);
  expect(payload.floors[0].node_distances_m).toEqual({});
  expect(payload.floors[0].nodes.length).toBeGreaterThan(500);
  await expect(page.getByText(/Graph contract verified/)).toBeVisible();
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download JSON' }).click();
  expect((await download).suggestedFilename()).toBe('graph.json');

  await page.getByLabel('Destination', { exact: true }).fill('missing-room');
  await page.getByRole('button', { name: 'Calculate route' }).click();
  await expect(page.getByText(/UNKNOWN_LOCATION/)).toBeVisible();
  await page.getByLabel('Destination', { exact: true }).fill('EXIT');
  await page.getByRole('button', { name: 'Calculate route' }).click();
  await expect(page.getByText('You have arrived at EXIT.')).toBeVisible();

  const id = new URL(response.url()).pathname.split('/').at(-2);
  const building = await (await request.get(`/api/testing/buildings/${id}`)).json();
  const source = await request.get(`/api/testing/buildings/${id}/images/f1/original`);
  expect(source.status()).toBe(200);
  await page.getByLabel('Floor plan file').setInputFiles({ name: 'uploaded.png', mimeType: 'image/png', buffer: await source.body() });
  await page.getByLabel('Building name').fill('Uploaded plan');
  await page.getByRole('button', { name: 'Run ingestion' }).click();
  await expect(page.getByRole('heading', { name: 'Uploaded plan' })).toBeVisible({ timeout: 35_000 });
  await expect(page.getByText('review_required', { exact: true }).first()).toBeVisible();
  const annotations = {
    floors: [{
      floor_id: 'f1', level: 1, name: 'Floor 1', reviewed: true,
      regions: building.regions.map((region: { region_id: string }) => ({ region_id: region.region_id, accessible: true })),
      portals: building.portals.map(({ portal_id, type, region_ids, segment, traversal }: Record<string, unknown>) =>
        ({ portal_id, type, region_ids, segment, traversal })),
    }],
  };
  await page.getByLabel('Corrections', { exact: false }).setInputFiles({
    name: 'corrections.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(annotations)),
  });
  await page.getByLabel('Drawing convention').selectOption('tinted_v1');
  await page.getByRole('button', { name: 'Run ingestion' }).click();
  await expect(page.getByText('reviewed', { exact: true })).toBeVisible({ timeout: 35_000 });
  const box = (await page.getByLabel('Interactive floor plan').boundingBox())!;
  const scale = Math.min(box.width / 480, box.height / 340) * .83;
  await page.mouse.click(box.x + (box.width - 480 * scale) / 2 + 104 * scale,
    box.y + (box.height - 340 * scale) / 2 + 80 * scale);
  await page.getByRole('button', { name: 'Set source' }).click();
  await page.getByLabel('Destination', { exact: true }).fill('EXIT');
  await page.getByRole('button', { name: 'Calculate route' }).click();
  await expect(page.getByText('You have arrived at EXIT.')).toBeVisible();
  await page.screenshot({ path: 'test-results/live-dashboard.png', fullPage: true });
});

test('multifloor switches, accessible lift and unreachable scenario', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: /^Accessible navigation/ }).click();
  await expect(page.getByText(/Take Main lift to Floor 2/)).toBeVisible({ timeout: 35_000 });
  await page.getByLabel('Map floor').selectOption('f2');
  await expect(page.getByLabel('Map floor')).toHaveValue('f2');
  await page.getByRole('button', { name: 'Zoom in' }).click();
  await expect(page.getByText('125%', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: /^Unreachable destination/ }).click();
  await expect(page.getByRole('alert')).toContainText('NO_ROUTE', { timeout: 35_000 });
  await expect(page.getByText('PASS', { exact: true }).first()).toBeVisible();
});

for (const scenario of ['obstacle', 'stairs', 'lift', 'invalid', 'review']) {
  test(`real demo verification for ${scenario}`, async ({ request }) => {
    const submitted = await request.post('/api/testing/demo', { data: { scenario } });
    expect(submitted.status()).toBe(202);
    const { job_id } = await submitted.json();
    await expect.poll(async () => {
      const result = await request.get(`/api/testing/jobs/${job_id}`);
      return (await result.json()).status;
    }, { timeout: 35_000 }).toBe('ready');
    const result = await (await request.get(`/api/testing/jobs/${job_id}`)).json();
    expect(result.scenario.passed, result.scenario.observed).toBe(true);
  });
}

test('real architectural upload produces provisional routes and diagnostics', async ({ page }) => {
  await page.goto('/');
  await page.getByLabel('Floor plan file').setInputFiles('../tests/fixtures/architectural-upload.jpg');
  await page.getByLabel('Building name').fill('Architectural regression');
  await page.getByLabel('Drawing convention').selectOption('tinted_v1');
  await page.getByRole('button', { name: 'Run ingestion' }).click();
  await expect(page.getByRole('heading', { name: 'Architectural regression' })).toBeVisible({ timeout: 35_000 });
  const maskResponse = page.waitForResponse(response => response.url().endsWith('/images/f1/free'));
  await page.getByRole('button', { name: 'Walkable', exact: true }).click();
  const mask = await maskResponse;
  expect(mask.ok()).toBe(true);
  const pixels = await page.evaluate(async (url) => {
    const bitmap = await createImageBitmap(await (await fetch(url)).blob());
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext('2d')!;
    context.drawImage(bitmap, 0, 0);
    const data = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
    let white = 0;
    for (let i = 0; i < data.length; i += 4) if (data[i] === 255) white++;
    return { width: bitmap.width, height: bitmap.height, white, total: data.length / 4, corner: data[0] };
  }, mask.url());
  expect([pixels.width, pixels.height]).toEqual([1554, 1254]);
  expect(pixels.white / pixels.total).toBeGreaterThan(.15);
  expect(pixels.white / pixels.total).toBeLessThan(.30);
  expect(pixels.corner).toBe(0);
  await expect(page.getByText(/TINT_PALETTE_NOT_FOUND/)).toBeVisible();
  await expect(page.getByText(/Provisional interior\./)).toBeVisible();
  await expect(page.getByText(/wall components · \d+ OCR labels/)).toBeVisible();
  await page.getByLabel('Source', { exact: true }).fill('DINING');
  await page.getByLabel('Destination', { exact: true }).fill('LIVING ROOM');
  await page.getByRole('button', { name: 'Calculate route' }).click();
  await expect(page.getByText('You have arrived at LIVING ROOM.')).toBeVisible({ timeout: 15_000 });
  await page.getByLabel('Destination', { exact: true }).fill('BEDROOM');
  await page.getByRole('button', { name: 'Calculate route' }).click();
  await expect(page.getByRole('alert')).toContainText('NO_ROUTE');
});

test('approve a marked bedroom doorway on the actual uploaded plan and export', async ({ page, request }) => {
  await page.goto('/');
  await page.getByLabel('Floor plan file').setInputFiles('../tests/fixtures/architectural-upload.jpg');
  const loaded = page.waitForResponse(response => /\/api\/testing\/buildings\/\w+$/.test(response.url()));
  await page.getByRole('button', { name: 'Run ingestion' }).click();
  const building = await (await request.get((await loaded).url())).json();
  const observations = building.floors[0].label_observations;
  const room = (name: string) => observations.find((o: { detection: { text: string } }) => o.detection.text === name).region_id;
  const door = building.portals.find((p: { region_ids: string[] }) =>
    p.region_ids.includes(room('BEDROOM')) && p.region_ids.includes(room('DINING')));
  expect(door).toBeTruthy();
  await page.getByRole('button', { name: 'Openings', exact: true }).click();
  await page.getByRole('button', { name: 'Mark doorway', exact: true }).click();
  const canvas = page.getByLabel('Interactive floor plan');
  await canvas.scrollIntoViewIfNeeded();
  const box = (await canvas.boundingBox())!;
  const { width, height } = building.floors[0];
  const scale = Math.min(box.width / width, box.height / height) * .83;
  for (const [x, y] of door.segment) {
    await page.mouse.click(box.x + (box.width - width * scale) / 2 + (x + .5) * scale,
      box.y + (box.height - height * scale) / 2 + (y + .5) * scale);
  }
  await expect(page.getByText(/2\/2 marked/)).toBeVisible();
  await page.getByRole('button', { name: 'Confirm marked doorway' }).click();
  await expect(page.getByText(/1 accepted/)).toBeVisible({ timeout: 35_000 });
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export corrections' }).click();
  expect((await download).suggestedFilename()).toBe('corrections.json');
  await page.getByLabel('Source', { exact: true }).fill('DINING');
  await page.getByLabel('Destination', { exact: true }).fill('BEDROOM');
  await page.getByRole('button', { name: 'Calculate route' }).click();
  await expect(page.getByText('You have arrived at BEDROOM.', { exact: true })).toBeVisible({ timeout: 15_000 });
  const buildingDownload = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download building' }).click();
  expect((await buildingDownload).suggestedFilename()).toBe('building.json');
  await page.getByRole('button', { name: 'Check graph export' }).click();
  await expect(page.getByText(/Graph contract verified/)).toBeVisible({ timeout: 15_000 });
});
