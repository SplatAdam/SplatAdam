const $ = s => document.querySelector(s)
let zh = new URLSearchParams(location.search).get('lang') === 'zh'
const t = (en, cn) => zh ? cn : en
const translations = [...document.querySelectorAll('[data-zh]')].map(el => [el, el.textContent])

// Evaluate the finite-schedule example analytically. The Python example runs
// both optimizers independently and checks the step-1 prediction against Adam.
function trace(again) {
  const b1 = .9, b2 = .999, lr = .1, r = b1 / Math.sqrt(b2)
  const b = step => Math.sqrt(1 - b2**step) / (1 - b1**step)
  const F = Array(21).fill(0)
  for (let k = 20; k > 0; --k) F[k-1] = r * (lr * b(k) + F[k])
  let dense = 1, eq = 1, m = 0, v = 0, mz = 0, vz = 0
  const x = [], z = []
  for (let k = 1; k <= 20; ++k) {
    const active = k === 1 || (again && k === 12)
    const g = active ? dense : 0
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g*g
    dense -= lr*b(k)*m/Math.sqrt(v)
    const predicted = vz ? r*mz/Math.sqrt(vz) : 0
    const gz = active ? eq : 0
    mz = b1*mz + (1-b1)*gz
    vz = b2*vz + (1-b2)*gz*gz
    if (active) eq -= (lr*b(k) + F[k]) * (mz/Math.sqrt(vz) - predicted)
    x.push(dense)
    z.push(eq)
  }
  return {x,z}
}
let mode = 'once'
const traces = {once: trace(false), again: trace(true)}
const X = i => 45 + i * 25
const Y = value => 205 - (value - .3) * 290
const line = (values, color, end) => {
  const path = values.map((value, i) => X(i) + ',' + Y(value))
  return '<polyline fill="none" stroke="' + color + '" stroke-width="3" opacity="0.24" points="' + path.join(' ') + '"/>' +
    '<polyline fill="none" stroke="' + color + '" stroke-width="3" points="' + path.slice(0, end + 1).join(' ') + '"/>' +
    '<circle cx="' + X(end) + '" cy="' + Y(values[end]) + '" r="6" stroke="white" stroke-width="2" fill="' + color + '"/>'
}
function plot() {
  const {x,z} = traces[mode]
  const i = +$('#step').value - 1
  let svg = ''
  for (const n of [.3, .5, .7, .9]) {
    svg += '<path stroke="#dde4f2" d="M45 ' + Y(n) + 'h475"/><text x="5" y="' + (Y(n)+5) + '" fill="#59627b">' + n + '</text>'
  }
  svg += '<path stroke="#8d96ac" stroke-dasharray="4 5" d="M45 31h475"/>' +
    '<text x="520" y="20" text-anchor="end" fill="#53617a">' + t('Freeze at 0.900000', '直接冻结在 0.900000') + '</text>'
  for (const j of [0, 4, 11, 15, 19]) {
    const active = j === 0 || (mode === "again" && j === 11)
    if (active) svg += '<rect x="' + (X(j)-9) + '" y="14" width="18" height="191" fill="#2049ed" opacity=".08"/>'
    svg += '<text x="' + X(j) + '" y="231" fill="' + (active ? '#2049ed' : '#59627b') + '" text-anchor="middle">' + (j+1) + '</text>'
  }
  svg += '<path stroke="#65728a" stroke-dasharray="4 3" d="M' + X(i) + ' 14v191"/>'
  $('#plot').innerHTML = svg + line(x, '#c45523', i) + line(z, '#2049ed', i)
  $('#tick').textContent = String(i + 1).padStart(2, '0') + ' / 20'
  $('#xval').textContent = x[i].toFixed(6)
  $('#zval').textContent = z[i].toFixed(6)
  if (mode === 'once') {
    const left = (x[i]-z[i]).toFixed(6)
    $('#observation').textContent = i === 19
      ? t('Adam reaches 0.469667. SplatAdam computed this endpoint 19 steps earlier.', 'Adam 到达 0.469667。SplatAdam 提前 19 步就算出了这个终点。')
      : t('Current position − distance left = endpoint', '当前位置 − 剩余距离 = 平衡坐标') +
        ' · ' + x[i].toFixed(6) + ' − ' + left + ' ≈ ' + z[i].toFixed(6)
  } else {
    $('#observation').textContent = i < 11
      ? t('Step 12 will bring new evidence. Until then, the endpoint stays at 0.469667.', '第 12 步将有新观测。在此之前，平衡坐标保持在 0.469667。')
      : t('At step 12 the two positions yield different gradients. SplatAdam revises its endpoint to 0.350604.', '第 12 步，两种方法在不同位置获得不同梯度。SplatAdam 把预测终点修正为 0.350604。')
  }
}
document.querySelectorAll('[data-mode]').forEach(btn => {
  btn.onclick = () => {
    pause()
    mode = btn.dataset.mode
    select('#observations', 'mode', mode)
    $('#step').value = mode === 'again' ? 12 : 1
    plot()
  }
})
let timer
function pause() {
  clearInterval(timer)
  timer = null
  $('#play').textContent = '▶'
}
$('#play').onclick = () => {
  if (timer) return pause()
  if (+$('#step').value === 20 || +$('#step').value === 11) $('#step').value = 1
  plot()
  $('#play').textContent = 'Ⅱ'
  timer = setInterval(() => {
    $('#step').stepUp()
    plot()
    if (+$('#step').value === 20) pause()
  }, 400)
}
$('#step').oninput = () => { pause(); plot() }
document.addEventListener('visibilitychange', () => { if (document.hidden) pause() })

// End-to-end times and optimizer medians have separate columns and units.
const datasets = {
  fixed: [
    ['Dense Adam (foreach)','2,720.3','140.61','36.93','22.697'],
    ['SplatAdam SR-BF16','1,860.3','38.56','29.44','22.686']
  ],
  public: [
    ['Dense Adam','1,024','12.81','3.49','28.135'],
    ['SelectiveAdam','846','6.19','3.49','28.038'],
    ['HiGS-Lazy FP32','928','8.73','3.57','28.080'],
    ['SplatAdam FP32','844','5.20','3.04','28.180'],
    ['SplatAdam SR-BF16','846','5.34','2.81','28.126']
  ],
  smbu: [
    ['Dense Adam (chunked)','2,004.3','106.60','15.75','22.179'],
    ['SelectiveAdam','747.9','21.03','15.56','22.237'],
    ['HiGS-Lazy FP32','803.2','29.66','24.37','22.050'],
    ['SplatAdam FP32','606.9','14.48','12.92','22.312'],
    ['SplatAdam SR-BF16','623.4','15.38','11.51','22.321']
  ],
  pinggu: [
    ['Dense Adam (default)','70.79','48.20','14.62','22.3247'],
    ['Dense Adam (fused)','48.60','26.56','13.49','22.3247'],
    ['SplatAdam FP32','24.38','2.07','11.59','22.3249'],
    ['SplatAdam SR-BF16','24.46','2.24','10.62','22.3249'],
    ['SplatAdam + SHrank','24.46','2.21','9.69','22.3251']
  ]
}
let current = 'smbu'
function select(group, attr, value) {
  for (const button of $(group).children) {
    button.setAttribute('aria-pressed', String(button.dataset[attr] === value))
  }
}
function results(key) {
  current = key
  select('#workloads', 'set', key)
  $('#timeHead').textContent = key === 'pinggu' ? t('Loop (s)', '训练循环 (s)') : t('End-to-end (s)', '端到端 (s)')
  $('#summary').textContent = {
    fixed: t('At a fixed 28.33M Gaussians, SR-BF16 saved 7.49 GiB of peak allocation (20.3%) and cut training time by 31.6%. PSNR decreased by 0.011 dB.', '固定 2833 万个高斯，SR-BF16 将峰值分配显存降低 7.49 GiB（20.3%），训练时间缩短 31.6%，PSNR 下降 0.011 dB。'),
    public: t('Across 11 public 3DGS scenes, FP32 cut mean training time from 1,024 to 844 seconds. Nine runs were faster. Playroom and counter were slower.', '11 个公开 3DGS 场景的平均训练时间从 1,024 秒缩短到 844 秒。FP32 在其中 9 个场景更快，playroom 和 counter 用时更长。'),
    smbu: t('On 15 million surfels with compact gradients, FP32 trained 3.30× faster than chunked Adam and 1.23× faster than SelectiveAdam.', '在 1500 万面元、紧凑梯度的 2DGS 实验中，FP32 端到端速度是分块 Adam 的 3.30 倍、SelectiveAdam 的 1.23 倍。'),
    pinggu: t('With only 1.178% mean visibility, pooled SplatAdam accelerated optimizer steps by 12.0× and the fine-tuning loop by 1.99× over fused Adam. Peak allocation fell 28.2%.', '平均可见率为 1.178%。与融合版 Adam 相比，pooled 模式的优化器单步加速 12.0 倍，微调循环加速 1.99 倍，峰值分配显存降低 28.2%。')
  }[key]
  $('#rows').innerHTML = datasets[key].map(row =>
    '<tr class="' + (row[0].startsWith('SplatAdam') ? 'ours' : '') + '">' +
    row.map(cell => '<td>' + cell + '</td>').join('') + '</tr>').join('')
  const headers = ['', key === 'pinggu' ? t('Loop · s', '循环 · s') : t('Total · s', '总计 · s'),
                   t('Step · ms', '单步 · ms'), t('Peak · GiB', '峰值 · GiB'), 'PSNR · dB']
  document.querySelectorAll('#rows td').forEach(cell => { cell.dataset.label = headers[cell.cellIndex] })
  $('#caveat').textContent = {
    fixed: t('Uncapped 3DGS, 2736 × 1824, 10k steps, same LiDAR initialization. This experiment is separate from the 24 GiB capacity test.', '3DGS，无分配上限，2736 × 1824，1 万步，相同激光雷达初始化。与 24 GiB 容量实验分开计量。'),
    public: t('30k steps per scene, one seed, equal scene weights. Optimizer time is measured late in training. The 0.045 dB mean PSNR difference was small (p = 0.067).', '每个场景 3 万步、一个种子，场景等权。优化器计时取自训练后期。平均 PSNR 相差 0.045 dB（p = 0.067）。'),
    smbu: t('15k steps, 199k initial SfM points, no LiDAR. This run used a compact-gradient renderer. The standard 2DGS patch alone does not reproduce that configuration.', '1.5 万步，19.9 万个 SfM 初始点，无激光雷达。此实验采用紧凑梯度渲染器，仅应用标准 2DGS 补丁无法复现该配置。'),
    pinggu: t('1,000 steps from a shared checkpoint, 50 validation views, gsplat 1.5.3, packed, dense gradients. Loop timing excludes disk loading and validation. Step medians exclude 100 warm-up steps.', '从同一检查点微调 1000 步，50 个验证视角，gsplat 1.5.3，packed 模式、稠密梯度。训练循环不含读盘和验证，单步中位数剔除前 100 步。')
  }[key] + t(' Peak is allocated tensor memory on a modified 48 GB RTX 4090.', ' 峰值指改装版 48 GB RTX 4090 上的张量分配峰值。')
}
document.querySelectorAll('[data-set]').forEach(b => { b.onclick = () => results(b.dataset.set) })
document.querySelectorAll('a[href="#results"]').forEach(a => { a.onclick = () => results(a.dataset.view || 'smbu') })

$('#wipe').oninput = e => $('#comparison').style.setProperty('--pos', e.target.value + '%')

let task = 'gaussians'
function capacity(key) {
  task = key
  select('#capacityModes', 'task', key)
  const gs = key === 'gaussians'
  const runs = gs
    ? [['Adam (chunked)',18,20.46],['FP32',21,20.10],['SR-BF16',24,20.74]]
    : [['Dense Adam',20,21.09],['FP32',24.06,21.76],['SR-BF16',24.35,19.75]]
  $('#capacityBars').innerHTML = runs.map(([label,n,peak]) =>
    '<div class="bar"><div><b>' + label + ' · ' + n + 'M</b><span>' +
    peak.toFixed(2) + ' GiB</span></div><i style="width:' + (n/25*100) + '%"></i></div>'
  ).join('')
  $('#capacityNote').textContent = gs
    ? t('5 MP, 10k steps, unified SH. Bars show the largest completed counts tested. At 24M, SR-BF16 finished in 1,767.6 s vs. 1,848.7 s for chunked Adam at 18M.', '500 万像素，1 万步，统一球谐张量。柱长为测试中完成训练的最大基元数。SR-BF16 训练 2400 万高斯耗时 1767.6 秒，分块 Adam 训练 1800 万高斯耗时 1848.7 秒。')
    : t('18k steps, no LiDAR. Targeting 25M, Dense Adam ran out of memory at 21.85M. SR-BF16 finished at 24.35M. Both methods showed artifacts in some oblique views.', '1.8 万步，无激光雷达。以 2500 万面元为目标时，Dense Adam 增至 2185 万时显存不足。SR-BF16 以 2435 万面元完成训练。部分斜视角下两种方法均有伪影。')
}
document.querySelectorAll('[data-task]').forEach(btn => { btn.onclick = () => capacity(btn.dataset.task) })

let channels = '59'
function memory(ch) {
  channels = ch
  select('#formats', 'ch', ch)
  const n = Number($('#count').value)
  $('#number').textContent = n + 'M'
  const bytes = ch === '59' ? [472,284,188,96] : [464,276,180,88]
  const saved = ((bytes[0] - bytes[3]) * n * 1e6 / 2**30).toFixed(2)
  $('#saved').textContent = t('Pooling saves ' + saved + ' GiB of optimizer state vs. dense Adam.', '相比分配稠密 Adam 状态，pooled 模式节省 ' + saved + ' GiB 优化器状态显存。')
  $('#bars').innerHTML = ['Dense Adam','fp32','sr_bf16','pooled'].map((name,i) =>
    '<div class="bar"><div><b>' + name + '</b><span>' + bytes[i] + ' B × ' + n + 'M = ' +
      (bytes[i] * n * 1e6 / 2**30).toFixed(2) + ' GiB</span></div><i style="width:' +
      (bytes[i] * 100 / bytes[0]) + '%"></i></div>').join('')
}
$('#count').oninput = () => memory(channels)
document.querySelectorAll('[data-ch]').forEach(b => { b.onclick = () => memory(b.dataset.ch) })

function setupVideo() {
  const player = $('#player'), video = $('#player video')
  const play = $('#video-play'), position = $('#video-position'), full = $('#video-full')
  const chapters = $('#chapters')
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  let inView = false, manual = null
  const clock = s => '0:' + String(Math.floor(s)).padStart(2, '0')
  function update() {
    const time = video.currentTime
    play.classList.toggle('playing', !video.paused)
    play.setAttribute('aria-label', video.paused ? t('Play','播放') : t('Pause','暂停'))
    position.value = time
    position.setAttribute('aria-valuetext', clock(time))
    $('#video-time').textContent = clock(time) + ' / ' + clock(+position.max)
    select('#chapters', 'time', time < 12.6 ? '0' : '12.6')
  }
  function sync() {
    const wantsPlay = manual ?? (!reduced.matches && !navigator.connection?.saveData)
    if (inView && !document.hidden && wantsPlay) video.play().catch(update)
    else video.pause()
  }
  function seek(seconds) {
    if (video.readyState === 0) video.preload = 'auto'
    video.currentTime = seconds
    update()
  }
  function localize() {
    const path = 'assets/SplatAdam-aerial-' + t('en','zh')
    if (video.getAttribute('src') !== path + '.mp4') {
      const time = video.currentTime
      video.poster = path + '.jpg'
      video.src = $('#video-file').href = path + '.mp4'
      if (time) seek(time)
      sync()
    }
    position.setAttribute('aria-label', t('Video position','视频进度'))
    full.setAttribute('aria-label', document.fullscreenElement ?
      t('Exit full screen','退出全屏') : t('Full screen','全屏'))
    update()
  }
  if (!video.canPlayType('video/mp4') || !('IntersectionObserver' in window)) return localize
  video.controls = false
  video.muted = true
  chapters.hidden = $('.video-controls').hidden = false
  play.onclick = video.onclick = () => { manual = video.paused; sync() }
  position.oninput = () => seek(+position.value)
  for (const btn of chapters.children) btn.onclick = () => {
    seek(+btn.dataset.time)
    manual = true
    sync()
  }
  full.hidden = !document.fullscreenEnabled && !video.webkitEnterFullscreen
  full.onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen()
    else if (document.fullscreenEnabled) player.requestFullscreen()
    else video.webkitEnterFullscreen()
  }
  video.onplay = video.onpause = video.ontimeupdate = update
  document.addEventListener('fullscreenchange', localize)
  document.addEventListener('visibilitychange', sync)
  reduced.addEventListener('change', sync)
  new IntersectionObserver(([entry]) => {
    inView = entry.intersectionRatio >= .4
    sync()
  }, {threshold: .4}).observe(video)
  return localize
}
const updateVideo = setupVideo()

$('#copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('#code').textContent)
    $('#copy').textContent = t('Copied', '已复制')
  } catch {
    window.getSelection().selectAllChildren($('#code'))
    $('#copy').textContent = t('Ctrl/Cmd + C', '请按 Ctrl/Cmd + C')
  }
  setTimeout(() => { $('#copy').textContent = t('Copy','复制') }, 2500)
}
function render() {
  document.documentElement.lang = zh ? 'zh-CN' : 'en'
  $('#lang').textContent = zh ? 'EN' : '中文'
  $('#lang').lang = zh ? 'en' : 'zh-CN'
  for (const [el, en] of translations) el.textContent = t(en, el.dataset.zh)
  updateVideo()
  plot()
  capacity(task)
  results(current)
  memory(channels)
}
$('#lang').onclick = () => {
  zh = !zh
  const url = new URL(location.href)
  if (zh) url.searchParams.set('lang', 'zh')
  else url.searchParams.delete('lang')
  history.replaceState(null, '', url)
  render()
}
render()
