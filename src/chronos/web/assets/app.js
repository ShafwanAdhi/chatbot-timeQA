import { element, showDetails, sourceLink } from './details.js'

const byId = id => document.getElementById(id)
const form = byId('ask')
const field = byId('question')
const submit = byId('submit')
const feedback = byId('feedback')
const welcome = byId('welcome')
const starterActions = byId('starter-actions')
const output = byId('output')
const loading = byId('loading')
const answerResult = byId('result')
const processDetails = byId('process-details')
const stages = byId('stages')

const statuses = {
  SUPPORTED: ['Terverifikasi', ''],
  TENTATIVE: ['Sementara', 'Tanggal pada sumber belum cukup presisi.'],
  UNVERIFIED: ['Belum terverifikasi', 'Kutipan menunjukkan penyebutan dalam sumber. Hubungan dengan waktu yang ditanya belum terverifikasi.'],
  INSUFFICIENT_EVIDENCE: ['Bukti tidak cukup', 'Korpus TimeQA yang aktif belum memberikan bukti yang cukup untuk pertanyaan ini.'],
}
const errors = {
  INVALID_INPUT: 'Masukkan pertanyaan antara 1 dan 2.000 karakter.',
  GROQ_RATE_LIMIT: 'Kuota Groq tercapai. Coba lagi nanti.',
  GROQ_TIMEOUT: 'Model terlalu lama merespons. Coba kirim ulang.',
  GROQ_NOT_CONFIGURED: 'Kunci Groq belum dikonfigurasi di server.',
  GROQ_AUTH: 'Server gagal mengautentikasi ke Groq.',
  GROQ_UNAVAILABLE: 'Groq sedang tidak tersedia. Coba lagi nanti.',
  GROQ_INVALID_OUTPUT: 'Respons model tidak valid. Coba kirim ulang.',
  INDEX_NOT_READY: 'Indeks TimeQA belum siap.',
  ENCODER_NOT_READY: 'Encoder TimeQA belum siap.',
}

async function checkHealth() {
  const badge = byId('health')
  let ready = false
  try {
    const response = await fetch('/health', {cache: 'no-store'})
    ready = response.ok && (await response.json()).status === 'ready'
  } catch {
    // Submission can still surface the endpoint-specific error.
  }
  badge.dataset.state = ready ? 'ready' : 'unavailable'
  byId('health-label').textContent = ready ? 'Layanan siap' : 'Layanan belum siap'
}

function showResult(question, data) {
  const {result, trace} = data
  const [status, qualification] = statuses[result.status]
  byId('asked').textContent = question
  byId('result-status').textContent = status
  byId('result-status').dataset.status = result.status
  const answers = result.answers?.length ? result.answers : result.answer ? [result.answer] : []
  const multipleAnswers = answers.length > 1
  byId('answer').textContent = multipleAnswers ? 'Jawaban' : (answers[0] || 'Jawaban belum ditemukan')
  const answerList = byId('answers')
  answerList.hidden = !multipleAnswers
  answerList.replaceChildren(...(multipleAnswers ? answers.map(answer => element('li', answer)) : []))
  byId('qualification').textContent = qualification
  byId('qualification').hidden = !qualification
  byId('conflicts').hidden = !result.conflicts.length
  byId('conflicts').textContent = 'Bukti bertentangan untuk ' + result.conflicts.join(', ')
  const evidence = byId('evidence')
  evidence.replaceChildren()
  for (const item of result.evidence) {
    const entry = element('li')
    if (multipleAnswers && item.answer) entry.append(element('strong', item.answer))
    entry.append(element('blockquote', item.quote))
    const link = sourceLink(item.source_url)
    if (link) entry.append(link)
    evidence.append(entry)
  }
  byId('sources').hidden = !result.evidence.length
  showDetails(stages, trace, result, status)
  welcome.hidden = true
  starterActions.hidden = true
  answerResult.hidden = false
  output.hidden = false
  processDetails.hidden = false
  output.scrollTop = 0
  byId('detail-content').scrollTop = 0
  output.tabIndex = 0
  return `${byId('answer').textContent}. ${status}.`
}

function fillQuestion(question) {
  field.value = question
  field.focus()
}

for (const example of document.querySelectorAll('[data-question]')) {
  example.title = example.dataset.question
  example.addEventListener('click', () => fillQuestion(example.dataset.question))
}

// Exact-match SUPPORTED legacy answers from TimeQA dev holdouts A and B.
const benchmarkQuestions = [
  'Butler Lampson became a member of what organization or association in 1984?',
  'Who was the director or manager of German Archaeological Institute at Athens from 1921 to 1929?',
  'Which title was conferred to Evgeni Vasiukov in 1958?',
  'Which site was the heritage designation of Chicago Board of Trade Building in Jun 1978?',
  'What was the position of Joseph Bradley Varnum between Aug 1809 and Oct 1810?',
  'What organization or association or team did Issai Schur join in 1922?',
]

byId('random-question').addEventListener('click', () => {
  const choices = benchmarkQuestions.filter(question => question !== field.value)
  fillQuestion(choices[Math.floor(Math.random() * choices.length)])
})

form.addEventListener('submit', async event => {
  event.preventDefault()
  if (submit.disabled) return
  const question = field.value.trim()
  if (!question) {
    feedback.classList.remove('visually-hidden')
    feedback.dataset.error = 'true'
    feedback.textContent = errors.INVALID_INPUT
    field.focus()
    return
  }
  submit.disabled = true
  welcome.hidden = false
  starterActions.hidden = false
  answerResult.hidden = true
  output.hidden = true
  processDetails.hidden = true
  output.removeAttribute('tabindex')
  loading.hidden = false
  feedback.dataset.error = 'false'
  feedback.classList.add('visually-hidden')
  feedback.textContent = 'Menganalisis pertanyaan dan mencari bukti TimeQA...'
  output.setAttribute('aria-busy', 'true')
  try {
    const response = await fetch('/api/v1/ask/trace', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question}),
    })
    const data = await response.json()
    if (!response.ok) {
      feedback.classList.remove('visually-hidden')
      feedback.dataset.error = 'true'
      feedback.textContent = errors[data.error?.code] || 'Permintaan gagal. Coba lagi.'
      return
    }
    feedback.textContent = showResult(question, data)
  } catch {
    feedback.classList.remove('visually-hidden')
    feedback.dataset.error = 'true'
    feedback.textContent = 'Layanan gagal merespons. Coba lagi.'
  } finally {
    loading.hidden = true
    submit.disabled = false
    output.setAttribute('aria-busy', 'false')
  }
})

checkHealth()
