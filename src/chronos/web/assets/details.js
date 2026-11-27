export function element(tag, text, className) {
  const node = document.createElement(tag)
  if (text != null) node.textContent = text
  if (className) node.className = className
  return node
}

export function sourceLink(value) {
  try {
    const url = new URL(value)
    if (url.origin === 'https://en.wikipedia.org' && url.pathname.startsWith('/wiki/')) {
      const link = element('a', 'Buka sumber Wikipedia')
      link.href = url.href
      link.target = '_blank'
      link.rel = 'noopener noreferrer'
      return link
    }
  } catch {
    return null
  }
  return null
}

function label(parent, key, value) {
  const row = element('p')
  row.append(element('span', key + ' ', 'detail-label'), String(value ?? '-'))
  parent.append(row)
}

function stage(parent, title, render, skipped) {
  const details = element('details')
  const summary = element('summary', title)
  const content = element('div')
  const caret = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  const use = document.createElementNS(caret.namespaceURI, 'use')
  caret.setAttribute('class', 'icon stage-caret')
  caret.setAttribute('aria-hidden', 'true')
  use.setAttribute('href', '/assets/phosphor.svg#caret-down')
  caret.append(use)
  if (skipped) {
    summary.append(element('small', 'Dilewati'))
    content.append(element('p', skipped))
  } else {
    render(content)
  }
  summary.append(caret)
  details.append(summary, content)
  parent.append(details)
}

function list(parent, items, render, empty) {
  if (!items.length) {
    parent.append(element('p', empty))
    return
  }
  const ul = element('ul', null, 'items')
  for (const item of items) {
    const li = element('li')
    render(li, item)
    ul.append(li)
  }
  parent.append(ul)
}

function fact(row, item) {
  label(row, 'Klaim', [item.subject, item.relation, item.object].join(' / '))
  label(row, 'Waktu', [item.start, item.end].filter(Boolean).join(' - ') || 'Tidak disebutkan')
  label(row, 'Jenis / polaritas', item.kind + ' / ' + item.polarity)
  row.append(element('blockquote', item.quote))
}

function candidate(row, item) {
  label(row, 'Grounding usulan', item.decision)
  if (item.passage_id) label(row, 'ID passage', item.passage_id)
  if (item.resolved_object) label(row, 'Label sumber', item.resolved_object)
  fact(row, item.candidate)
}

export function showDetails(parent, trace, result, status) {
  parent.replaceChildren()
  const unresolved = 'Parser tidak menemukan batas waktu yang dapat diproses.'
  const query = trace.query
  stage(parent, 'Parsing pertanyaan', content => {
    label(content, 'Subjek', query.subject || null)
    label(content, 'Relasi', query.relation)
    label(content, 'Operator', query.operator)
    label(content, 'Awal', query.start)
    label(content, 'Akhir', query.end)
    label(content, 'Cakupan', query.coverage)
    if (query.anchors.length) label(content, 'Rujukan peristiwa', query.anchors.join(', '))
  })
  stage(parent, 'Retrieval', content => {
    list(content, trace.retrieval, (row, hit) => {
      label(row, 'Passage ' + hit.rank, hit.passage_id)
      label(row, 'BM25 / E5 / RRF', [hit.bm25_rank ?? '-', hit.dense_rank ?? '-', hit.rrf_score.toFixed(4)].join(' / '))
      row.append(element('blockquote', hit.text))
      const link = sourceLink(hit.source_url)
      if (link) row.append(link)
    }, 'Tidak ada passage yang ditemukan.')
  }, trace.retrieval === null ? unresolved : null)
  stage(parent, 'Ekstraksi fakta', content => {
    list(content, trace.extraction, candidate, 'Ekstraktor tidak mengusulkan fakta.')
  }, trace.extraction === null ? (trace.retrieval === null ? unresolved : 'Retrieval tidak menemukan passage.') : null)
  const reviews = Object.entries(trace.verification)
  stage(parent, 'Verifikasi', content => {
    const names = {initial: 'Verifikasi awal', recovery: 'Pemulihan', partial_time: 'Tanggal parsial'}
    for (const [phase, items] of reviews) {
      content.append(element('h4', names[phase]))
      list(content, items, (row, item) => {
        label(row, item.approved ? 'Diterima' : 'Ditolak', item.reason)
        label(row, 'ID passage', item.fact.source_id)
        fact(row, item.fact)
      }, '')
    }
  }, !reviews.length ? (trace.retrieval === null ? unresolved : 'Tidak ada klaim yang memerlukan peninjauan tambahan.') : null)
  const reasoning = trace.reasoning
  stage(parent, 'Penalaran dan pemulihan', content => {
    label(content, 'Sebelum pemulihan', reasoning.before_recovery.join('; ') || 'Kosong')
    label(content, 'Sesudah pemulihan', reasoning.after_recovery.join('; ') || 'Kosong')
    label(content, 'Pemulihan', reasoning.recovery_attempted ? 'Dijalankan' : 'Dilewati')
    if (reasoning.recovery_attempted) label(content, 'Petunjuk jawaban', reasoning.answer_hint || 'Kosong')
    label(content, 'Pemeriksaan tanggal parsial', reasoning.partial_time_attempted ? 'Dijalankan' : 'Dilewati')
    if (reasoning.before_unverified) label(content, 'Sebelum fallback belum terverifikasi', reasoning.before_unverified.join('; ') || 'Kosong')
    if (reasoning.source_label) label(content, 'Label sumber', reasoning.source_label)
    if (reasoning.source_label_error) label(content, 'Galat label sumber', reasoning.source_label_error)
    if (reasoning.conflicts.length) label(content, 'Konflik', reasoning.conflicts.join('; '))
    list(content, reasoning.facts, (row, item) => {
      label(row, 'Kecocokan waktu ketat', item.temporal_match)
      label(row, 'Subjek / relasi cocok', [item.subject_matches, item.relation_matches].map(match => match ? 'Ya' : 'Tidak').join(' / '))
      fact(row, item)
    }, 'Tidak ada fakta yang dapat diperiksa.')
    if (reasoning.recovery_extraction.length) {
      content.append(element('h4', 'Kandidat pemulihan'))
      list(content, reasoning.recovery_extraction, candidate, '')
    }
  }, reasoning === null ? unresolved : null)
  stage(parent, 'Jawaban akhir', content => {
    label(content, 'Status', status)
    label(content, 'Jawaban', result.answer || 'Kosong')
    label(content, 'Kutipan sumber', result.evidence.length)
  })
}
