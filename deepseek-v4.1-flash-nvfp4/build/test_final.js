const puppeteer = require('puppeteer-core');
const path = require('path');
(async () => {
  const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true, protocolTimeout: 300000,
    args: ['--no-sandbox','--allow-file-access-from-files','--enable-webgl','--ignore-gpu-blocklist','--window-size=1600,900'] });
  const page = await browser.newPage();
  await page.setViewport({ width: 1600, height: 900 });
  page.on('pageerror', e => console.log('PAGEERR', e.message));
  page.on('console', m => { if (m.type()==='error') console.log('ERR', m.text().slice(0,240)); });
  await page.goto('file://' + path.resolve('index.html'), { waitUntil: 'domcontentloaded', timeout: 180000 });
  await page.waitForFunction('window.__gardenReady === true', { timeout: 240000, polling: 500 });
  await new Promise(r => setTimeout(r, 5000));
  await page.screenshot({ path: 'previews/viewer_final_day.png' });
  await page.click('#btn-night');
  await new Promise(r => setTimeout(r, 4000));
  await page.screenshot({ path: 'previews/viewer_final_night.png' });
  console.log('FINAL VIEWER OK');
  await browser.close();
})();
