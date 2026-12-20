// Playwright harness: real local assets, mock API responses. No app server or
// inference process is started on the developer's device. Not a quality test.
async (page) => {
  // This harness is loaded from the OpenCode workspace parent of this repo.
  // route.fulfill(path) serves real files directly, without a local server.
  const root = 'humanforge';
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('http://humanforge.test/**', async route => {
    const request = route.request(), url = new URL(request.url());
    const send = value => route.fulfill({json:value});
    if (url.pathname === '/api/settings') return send({values:{'interface.theme':'light'},fields:[],groups:[]});
    if (url.pathname === '/api/system') return send({engine_mode:'real',gpus:[],gpu_diagnostics:{message:'Browser test fixture; no GPU inference.'},readiness:{}});
    if (url.pathname === '/api/health') return send({ok:true});
    if (url.pathname === '/api/history') return send({items:[],counts:{}});
    if (url.pathname === '/api/writing-jobs') return send({id:'testjob',state:'queued'});
    if (url.pathname === '/api/writing-jobs/testjob') return send({state:'done',result:{output:'The team will present the findings on Monday.',changed_fraction:.42,engine:'Browser fixture (not model inference)'}});
    if (url.pathname.startsWith('/api/')) return send({});
    if (url.pathname.includes('..')) return route.fulfill({status:404});
    const file = url.pathname.startsWith('/static/') ? root + url.pathname : root + '/static/index.html';
    try {
      const extension = file.slice(file.lastIndexOf('.'));
      const contentType = {'.html':'text/html','.js':'text/javascript','.css':'text/css','.svg':'image/svg+xml','.woff2':'font/woff2'}[extension] || 'application/octet-stream';
      return route.fulfill({path:file,contentType});
    } catch { return route.fulfill({status:404}); }
  });
  await page.setViewportSize({width:1440,height:1000});
  await page.goto('http://humanforge.test/#/paraphrase');
  await page.locator('#weInput').fill('The findings of this report will be presented by the team on Monday.');
  await page.locator('#weRun').click();
  await page.waitForFunction(()=>document.querySelector('#weOutput')?.textContent.includes('The team will present'));
  await page.locator('#weStats').click();
  await page.locator('#wePanel').getByText('Writing statistics').waitFor();
  await page.screenshot({path:'.playwright-mcp/editor-light.png'});
  const overflow = await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.locator('#themeBtn').click();
  await page.screenshot({path:'.playwright-mcp/editor-dark.png'});
  await page.setViewportSize({width:390,height:844});
  await page.waitForFunction(()=>document.querySelector('.sidebar').getBoundingClientRect().right<=0);
  await page.screenshot({path:'.playwright-mcp/editor-mobile.png'});
  const mobileOverflow = await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
  await page.goto('http://humanforge.test/#/humanizer');
  await page.locator('#weInput').waitFor();
  const nativeBadge = await page.getByText('12B fine-tune / 2-bit QAT').count();
  if(errors.length || overflow || mobileOverflow || !nativeBadge) throw new Error(JSON.stringify({errors,overflow,mobileOverflow,nativeBadge}));
  return {errors,overflow,mobileOverflow,nativeBadge,scope:'Browser UI only; API mocked, no GPU/quality claim'};
}
