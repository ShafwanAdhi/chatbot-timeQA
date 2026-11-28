const music = document.getElementById('background-music')
const toggle = document.getElementById('music-toggle')

function syncPlayback() {
  toggle.setAttribute('aria-pressed', String(!music.paused))
}

music.addEventListener('playing', syncPlayback)
music.addEventListener('pause', syncPlayback)
toggle.addEventListener('click', () => {
  if (music.paused) void music.play().catch(syncPlayback)
  else music.pause()
})
toggle.hidden = false
