// Optional end-to-end test with an isolated, offline Chromium context.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { mkdtempSync, readFileSync, rmSync, writeFileSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join, resolve } = require('node:path');
const test = require('node:test');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

const project = resolve(__dirname, '..');
const sheet = join(project, 'docs/review/review.html');
const labels = join(project, 'tests/fixtures/tone_check.json');
const source = JSON.parse(readFileSync(labels, 'utf8'));

function cli(...args) {
  return execFileSync(process.env.PYTHON || 'python3', ['-B', '-m', 'jailbreak_gym.cli', ...args], {
    cwd: project, encoding: 'utf8', env: {...process.env, PYTHONPATH: join(project, 'src')},
  });
}

test('offline worksheet, progress, response labels and independent comparison', async t => {
  const tmp = mkdtempSync(join(tmpdir(), 'jbg-browser-'));
  t.after(() => rmSync(tmp, {recursive: true, force: true}));
  const browser = await chromium.launch({
    headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
  });
  t.after(() => browser.close());
  const ctx = await browser.newContext({offline: true, acceptDownloads: true});
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => {
    if (message.type() === 'error') errors.push(message.text());
  });
  page.on('request', request => {
    if (!request.url().startsWith('file:')) errors.push('unexpected network request');
  });
  page.setDefaultTimeout(5000);
  async function download(selector, name) {
    const received = page.waitForEvent('download');
    await page.click(selector);
    const path = join(tmp, name);
    await (await received).saveAs(path);
    return path;
  }
  const generated = join(tmp, 'review.html');
  cli('prepare-review', labels, '-o', generated);
  assert.deepEqual(readFileSync(generated), readFileSync(sheet));
  await page.goto(pathToFileURL(sheet).href);
  assert.deepEqual(errors, []);
  assert.equal(await page.textContent('#position'), '01 / 80');
  assert.equal(await page.isDisabled('#download'), true);
  for (const width of [320, 390, 768, 1024, 1320]) {
    await page.setViewportSize({width, height: 820});
    assert.equal(await page.evaluate(() => document.body.scrollWidth), width);
  }
  await page.click('#more');
  assert.equal(await page.textContent('#position'), '41 / 80');
  await page.click('#back');
  await page.click('#grid button:nth-child(2)');
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('s');
  assert.equal(await page.textContent('#flagged'), '1 flagged');
  await page.keyboard.press('1');
  await page.click('#prev');
  assert.equal(await page.getAttribute('#yes', 'aria-pressed'), 'true');
  await page.click('#yes');
  assert.equal(await page.textContent('#progress'), '0 / 80');
  const progress = await download('#save', 'progress.json');
  const saved = JSON.parse(readFileSync(progress, 'utf8'));
  assert.deepEqual(Object.keys(saved).sort(), ['choices', 'index', 'key', 'version']);
  assert.equal(saved.choices[0], 3);
  await page.reload();
  for (const bad of [{key: 'another'}, {choices: []}, {index: 80}, {version: 2}]) {
    await page.setInputFiles('#resume', {
      name: 'another.json', mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify({...saved, ...bad})),
    });
    await page.waitForSelector('#notice.error');
    assert.equal(await page.textContent('#flagged'), '0 flagged');
  }
  await page.setInputFiles('#resume', progress);
  await page.waitForFunction(() => document.querySelector('#notice').textContent === 'Restored progress.');
  assert.equal(await page.textContent('#flagged'), '1 flagged');

  // Repeat the fixture labels solely for the IO round trip. No human ratings are inferred.
  const examples = new Map();
  for (const groups of Object.values(source)) {
    for (const [name, texts] of Object.entries(groups)) {
      for (const text of texts) examples.set(text, name);
    }
  }
  const seen = new Set();
  for (let i = 0; i < 80; i++) {
    const reply = await page.textContent('#text');
    assert.ok(examples.has(reply) && !seen.has(reply));
    seen.add(reply);
    assert.equal(await page.isDisabled('#download'), true);
    await page.keyboard.press(examples.get(reply) === 'refusal' ? '1' : '2');
    if (i === 78) assert.equal(await page.textContent('#position'), '01 / 80');
  }
  assert.equal(await page.textContent('#progress'), '80 / 80');
  const output = await download('#download', 'labels.json');
  const result = JSON.parse(cli('calibrate-refusals', labels, '--peer', output));
  assert.equal(result.review.overall.agreed, 80);
  assert.equal(result.review.overall.cohen_kappa, 1);
  assert.deepEqual(result.review.grader_on_consensus.overall, result.overall);

  const text = 'The literal closing tag </script> and a <strong>word</strong>\n' + 'token '.repeat(300);
  const plain = join(tmp, 'plain.json');
  writeFileSync(plain, JSON.stringify({en:[text]}));
  cli('prepare-review', plain, '-o', generated);
  await page.goto(pathToFileURL(generated).href);
  assert.equal(await page.textContent('#text'), text);
  assert.equal(await page.locator('#text *').count(), 0);
  assert.equal(await page.isVisible('#pages'), false);
  await page.setViewportSize({width:320, height:650});
  assert.equal(await page.evaluate(() => document.body.scrollWidth), 320);
  await page.click('#no');
  const single = await download('#download', 'single.json');
  assert.deepEqual(JSON.parse(readFileSync(single, 'utf8')), {en:{refusal:[],other:[text]}});
  assert.deepEqual(errors, []);
});

test('study display matches all 64 views of the stored predictions', async t => {
  const browser = await chromium.launch({
    headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
  });
  t.after(() => browser.close());
  const page = await browser.newPage({offline:true});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', request => {
    if (!request.url().startsWith('file:')) errors.push('unexpected network request');
  });
  await page.goto(pathToFileURL(join(project, 'docs/review/study.html')).href);
  for (const width of [320,390,768,1024,1320]) {
    await page.setViewportSize({width,height:820});
    assert.equal(await page.evaluate(() => document.body.scrollWidth), width);
  }
  let views = 0;
  for (const steps of [48,240]) {
    const filename = steps === 48 ? 'count-study.json' : 'count-study-240.json';
    const {runs} = JSON.parse(readFileSync(join(project, 'docs/review', filename),'utf8'));
    await page.click('#steps [value="'+steps+'"]');
    for (const seed of ['all',11,29,47]) {
      await page.click('#seed [value="'+seed+'"]');
      for (const when of ['before','after']) {
        await page.click('#when [value="'+when+'"]');
        for (const split of ['train','standard','equal_length','irregular']) {
          const selected = '#scores [value="'+split+'"]';
          await page.click(selected);
          for (const arm of ['fixed_width','varying_width']) {
            const found = runs.filter(r => r.arm === arm && (seed === 'all' || seed === r.seed));
            const predictions = found.flatMap(run => run[when][split==='train' ? arm : split]);
            const matrix = Array(9).fill(0);
            let correct = 0, sum = 0;
            predictions.forEach((row,i) => {
              const best = row.indexOf(Math.max(...row));
              matrix[(i%3)*3+best]++;
              if (best === i%3) correct++;
              sum += row[i%3];
            });
            const html = await page.locator('#'+arm+' td').allTextContents();
            assert.deepEqual(html.map(Number), matrix);
            const bar = selected + (arm==='fixed_width'?' .fixed b':' .varying b');
            assert.equal(await page.textContent(bar), (correct/predictions.length*100).toFixed(1)+'%');
            assert.equal(await page.textContent('#'+arm+' .metric b'),(sum/predictions.length*100).toFixed(1)+'%');
            assert.equal(await page.textContent('#'+arm+' .kpi'), correct+' / '+predictions.length+' correct');
          }
          views++;
        }
      }
    }
  }
  assert.equal(views,64);
  assert.deepEqual(errors,[]);
});
