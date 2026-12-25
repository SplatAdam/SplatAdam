// A procedural point-cloud illustration. No scene data or external renderer needed.
(() => {
  const canvas = document.querySelector('#city')
  const ctx = canvas.getContext('2d')
  let seed = 98221
  const rand = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
  const points = []
  const scatter = d => (rand() + rand() + rand() - 1.5) * d
  function dot(x, y, z, tone, size = 1, noise = .044) {
    const d = Math.max(0, Math.hypot(x, y) - 6.7)
    const stray = rand() < .027 + d * .022
    noise += stray ? rand() * (.5 + .5 * d) : .012 * d * d
    const alpha = (stray ? .61 : 1) * (.5 + rand() * .49) * Math.max(.09, 1 - d * .2)
    points.push([x + scatter(noise), y + scatter(noise), z + scatter(noise), tone, (.56 + rand() * 1.13) * size, alpha])
  }
  // Sample the walls, window rows, parapet and roof of each block.
  function block(x, y, w, h, levels, base = 0, detail = true) {
    const z = base + levels * .51
    const n = Math.floor(w * h * 52)
    for (let i = 0; i < n; i++) dot(x + rand() * w, y + rand() * h, z, 3, .89)
    for (let side = 0; side < 4; ++side) {
      const alongX = side % 2 === 0
      const width = alongX ? w : h
      const face = (u, v, tone, size) => dot(x + (alongX ? u : side === 1 ? w : 0),
                                            y + (alongX ? side === 0 ? 0 : h : u), v, tone, size)
      const cols = Math.max(1, Math.round(width / .37))
      for (let k = 0; k < levels; k++) {
        const f = base + k * .51
        for (let i = 0; i < width * 39; i++) {
          const u = rand() * width
          const t = (u / width * cols) % 1
          const v = rand()
          const window = detail && t > .16 && t < .83 && v > .20 && v < .83
          if (window && rand() < .34) continue
          face(u, f + v * .51, window ? 0 : alongX ? 1 : 2, window ? .9 : 1.03)
        }
        for (let u = 0; u < width; u += .04) face(u, f, alongX ? 0 : 1, 1)
      }
      for (let u = 0; u < width; u += .03) face(u, z + .05, 0, .92)
      for (let v = base; v < z; v += .04) face(0, v, 1, 1.08)
    }
    if (detail && w > 1.1 && h > .9) {
      block(x + w * .28, y + h * .27, w * .25, h * .26, 1, z, false)
      for (let i = 0; i < 65; i++) dot(x + w * .42, y + h * .4, z + .49 + rand() * .62, 0, .76)
    }
  }
  function tree(x, y) {
    const h = .33 + rand() * .54
    for (let i = 0; i < 80; ++i) dot(x + scatter(.72 * h), y + scatter(.72 * h), h + scatter(.64 * h), rand() < .3 ? 0 : 1, 1.25)
  }
  for (let i = 0; i < 18500; i++) {
    const x = rand() * 19 - 9.5, y = rand() * 15 - 7.5
    const road = Math.abs(y - 2.5) < .85 || Math.abs(x + 2.8) < .72 || Math.abs(x - 3.85) < .65
    if (!road || rand() < .17) dot(x, y, 0, 3, 1.04)
  }
  for (let i = -9.3; i < 9.3; i += .035) {
    for (const y of [1.52, 1.65, 3.4, 3.53]) dot(i, y, 0, 1)
    if (i % .75 > .36) dot(i, 2.52, 0, 1)
    if (Math.abs(i) < 7.5) for (const x of [-3.55, -2.08, 3.17, 4.54]) dot(x, i, 0, 2)
  }
  for (let i = -8; i < 9; i += .65) {
    if (Math.abs(i + 2.8) > 1 && Math.abs(i - 3.85) > .9) {
      tree(i, 3.85)
      if (i < -.8 || i > 1.8) tree(i, 1.29)
    }
    if (i < 1.25 || i > 3.8) tree(-3.88, i)
  }
  for (let i = 0; i < 85; i++) tree(rand() * 15 - 7.5, -6.4 + rand() * 1.3)
  block(-1.8, -3.8, 4.6, 1.35, 5)
  block(-1.8, -2.45, 1.12, 3.2, 5)
  block(1.68, -2.45, 1.12, 3.2, 5)
  block(-.6, -2.38, 2.2, 1.45, 11)
  block(-.16, -.73, 1.24, 1.37, 2)
  block(-7.4, -3.85, 2.67, 1.88, 6)
  block(-7.5, -.94, 2.8, 1.29, 3)
  block(4.95, -4.25, 1.65, 4.3, 7)
  block(7.18, -4, 1.1, 3, 4)
  block(-6.9, 4.61, 2.46, 1.6, 4)
  block(-1.7, 4.54, 1.63, 2.32, 2)
  block(.57, 4.54, 2.4, 1.65, 2)
  block(5.15, 4.57, 2.69, 1.53, 3)
  const colors = ['#082576','#1744e3','#5376ff','#9db5ff']
  let angle = -.55, pitch = .59, frame
  // Sort on camera depth so nearer surfaces occlude farther points.
  function draw() {
    const rect = canvas.getBoundingClientRect()
    const ratio = Math.min(2, devicePixelRatio || 1)
    canvas.width = Math.round(rect.width * ratio)
    canvas.height = Math.round(rect.height * ratio)
    const unit = canvas.width / 22.8
    const c = Math.cos(angle), s = Math.sin(angle), sp = Math.sin(pitch), cp = Math.cos(pitch)
    const layers = Array.from({length: 90}, () => [])
    for (const p of points) {
      const d = (p[0]*s + p[1]*c) * cp + p[2] * sp
      layers[Math.min(89, Math.max(0, Math.floor(d * 3.4 + 41)))].push(p)
    }
    for (const layer of layers) for (const [x, y, z, color, size, alpha] of layer) {
      const u = canvas.width * .50 + (x*c - y*s) * unit
      const v = canvas.height * .55 + ((x*s + y*c) * sp - z * cp) * unit
      const r = size * unit * .052
      ctx.fillStyle = colors[color]
      ctx.globalAlpha = alpha
      ctx.fillRect(u, v, r, r * .85)
    }
  }
  function redraw() {
    cancelAnimationFrame(frame)
    frame = requestAnimationFrame(draw)
  }
  let drag
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId)
    drag = [e.clientX, e.clientY, angle, pitch]
  }
  canvas.onpointermove = e => {
    if (!drag) return
    angle = drag[2] + (e.clientX-drag[0]) * .008
    pitch = Math.min(1.1, Math.max(.28, drag[3]+(e.clientY-drag[1])*.005))
    redraw()
  }
  canvas.onlostpointercapture = () => { drag = null }
  canvas.onkeydown = e => {
    if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
      e.preventDefault()
      angle += e.key === 'ArrowLeft' ? -.14 : .14
      redraw()
    }
  }
  document.querySelector('#reset').onclick = () => { angle = -.55; pitch = .59; redraw() }
  new ResizeObserver(redraw).observe(canvas)
  draw()
})()
