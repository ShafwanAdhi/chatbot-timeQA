const music = document.getElementById('background-music')
const retryPlayback = new AbortController()
const options = {passive: true, signal: retryPlayback.signal}

function playMusic() {
  void music.play().then(
    () => retryPlayback.abort(),
    error => {
      if (error.name !== 'NotAllowedError') retryPlayback.abort()
    },
  )
}

function playAfterInteraction(event) {
  if (event.isTrusted) playMusic()
}

// Browsers that block audible autoplay can retry during a trusted user gesture.
document.addEventListener('click', playAfterInteraction, options)
document.addEventListener('keydown', playAfterInteraction, options)
playMusic()
