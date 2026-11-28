export function element(tag, text, className) {
  const node = document.createElement(tag)
  if (text != null) node.textContent = text
  if (className) node.className = className
  return node
}

function icon(name, className = 'icon') {
  const glyph = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  const use = document.createElementNS(glyph.namespaceURI, 'use')
  glyph.setAttribute('class', className)
  glyph.setAttribute('aria-hidden', 'true')
  use.setAttribute('href', '/assets/phosphor.svg#' + name)
  glyph.append(use)
  return glyph
}

export function sourceLink(value) {
  if (!value) return null
  let url
  try {
    url = new URL(value)
  } catch {
    return null
  }
  if (url.origin !== 'https://en.wikipedia.org' || !url.pathname.startsWith('/wiki/')) return null

  const slug = url.pathname.slice('/wiki/'.length)
  let title = slug
  try {
    title = decodeURIComponent(slug)
  } catch {
    // Keep the encoded title when the source contains an invalid escape.
  }
  const label = title ? 'Wikipedia · ' + title.replaceAll('_', ' ') : 'Buka sumber Wikipedia'
  const link = element('a', null, 'source-link')
  link.href = url.href
  link.target = '_blank'
  link.rel = 'noopener noreferrer'
  link.setAttribute('aria-label', label + ' (tab baru)')
  link.append(element('span', label), icon('arrow-up-right'))
  return link
}

const relations = {
  position_held: 'Jabatan', held_position: 'Jabatan', position: 'Jabatan',
  employer: 'Tempat bekerja', worked_for: 'Tempat bekerja', works_for: 'Tempat bekerja', employed_by: 'Tempat bekerja',
  played_for: 'Tim', team_played_for: 'Tim', member_of_sports_team: 'Tim',
  located_in: 'Lokasi', residence: 'Domisili', title: 'Gelar', title_conferred: 'Gelar',
  attained_title: 'Gelar', conferred_title: 'Gelar', spouse: 'Pasangan', married_to: 'Pasangan',
  attended: 'Institusi pendidikan', educated_at: 'Institusi pendidikan', school_attended: 'Institusi pendidikan',
  member_of_party: 'Keanggotaan partai', political_party: 'Keanggotaan partai', party_member: 'Keanggotaan partai',
  named_after: 'Asal nama', owner: 'Pemilik', owned_by: 'Pemilik', owns: 'Kepemilikan',
}

const grounding = {
  direct: 'Didukung langsung oleh kutipan',
  review_candidate: 'Perlu peninjauan',
  invalid_time: 'Format waktu tidak valid',
  unknown_span: 'Potongan kutipan tidak ditemukan',
  quote_mismatch: 'Kutipan tidak cocok dengan teks sumber',
  relation_mismatch: 'Relasi tidak sesuai dengan pertanyaan',
  unsupported_clause: 'Klaim belum didukung oleh kutipan',
  time_not_linked: 'Waktu belum terhubung dengan klaim',
  relation_not_linked: 'Relasi belum terhubung dengan klaim',
}

const reviewReasons = {
  subject: 'Subjek belum didukung',
  relation: 'Relasi belum didukung',
  object: 'Jawaban belum didukung',
  time: 'Waktu belum didukung',
  polarity: 'Pernyataan atau sanggahan belum didukung',
  ambiguous: 'Kutipan ambigu',
}

const timeMatches = {
  MATCH: 'Cocok', MISMATCH: 'Tidak cocok', UNKNOWN: 'Belum dapat dipastikan',
}

function display(labels, value) {
  if (typeof value !== 'string') return 'Tidak tersedia'
  return Object.hasOwn(labels, value) ? labels[value] : value.replaceAll('_', ' ')
}

function queryPeriod(query) {
  switch (query.operator) {
    case 'AT': return 'Pada ' + query.start
    case 'BEFORE': return 'Sebelum ' + query.start
    case 'AFTER': return 'Sesudah ' + query.start
    case 'BETWEEN': return query.start + ' – ' + query.end
    case 'BETWEEN_EVENTS': return 'Berdasarkan rujukan peristiwa'
    default: return 'Belum ditentukan'
  }
}

function definitions(fields) {
  const list = element('dl', null, 'detail-fields')
  for (const [name, value] of fields) {
    const row = element('div')
    row.append(element('dt', name), element('dd', String(value ?? 'Tidak tersedia')))
    list.append(row)
  }
  return list
}

function technical(parent, fields) {
  const details = element('details', null, 'technical-details')
  const summary = element('summary', 'Data teknis')
  summary.append(icon('caret-down', 'icon stage-caret'))
  details.append(summary, definitions(fields))
  parent.append(details)
}

function stage(parent, title, preview, render, skipped) {
  const details = element('details', null, 'stage')
  const summary = element('summary', null, 'stage-summary')
  const number = element('span', parent.childElementCount + 1, 'stage-number')
  number.setAttribute('aria-hidden', 'true')

  const label = element('span', null, 'stage-label')
  label.append(element('span', title, 'stage-title'))
  label.append(element('span', skipped ? 'Dilewati' : preview, 'stage-preview'))
  summary.append(number, label, icon('caret-down', 'icon stage-caret'))

  const content = element('div', null, 'stage-body')
  if (skipped) {
    details.dataset.state = 'skipped'
    content.append(element('p', skipped, 'stage-empty'))
  } else {
    render(content)
  }
  details.append(summary, content)
  parent.append(details)
}

function list(parent, items, render, empty) {
  if (!items.length) {
    parent.append(element('p', empty, 'stage-empty'))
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

function fact(row, item, primary, raw) {
  row.append(definitions([
    ...primary,
    ['Jawaban dalam klaim', item.object],
    ['Subjek', item.subject],
    ['Relasi', display(relations, item.relation)],
    ['Waktu', [item.start, item.end].filter(Boolean).join(' – ') || 'Tidak disebutkan'],
    ['Sifat klaim', item.polarity === 'NEGATED' ? 'Menyangkal' : 'Menyatakan'],
  ]), element('blockquote', item.quote))
  technical(row, [
    ...raw,
    ['Kode relasi', item.relation],
    ['Jenis waktu', item.kind],
    ['Polaritas', item.polarity],
  ])
}

function candidate(row, item) {
  const primary = [['Pemeriksaan kutipan', display(grounding, item.decision)]]
  if (item.resolved_object) primary.push(['Label sumber', item.resolved_object])
  fact(row, item.candidate, primary, [['Kode keputusan', item.decision], ['ID passage', item.passage_id]])
}

export function showDetails(parent, trace, result, status) {
  parent.replaceChildren()
  const unresolved = 'Parser tidak menemukan batas waktu yang dapat diproses.'
  const query = trace.query
  const period = queryPeriod(query)
  const querySummary = query.subject ? query.subject + ' · ' + period : 'Subjek belum dikenali · ' + period

  stage(parent, 'Parsing pertanyaan', querySummary, content => {
    const fields = [
      ['Subjek', query.subject || 'Belum dikenali'],
      ['Relasi', display(relations, query.relation)],
      ['Waktu yang dicari', period],
      ['Cakupan waktu', query.coverage === 'FULL' ? 'Seluruh periode' : 'Irisan periode'],
    ]
    if (query.anchors.length) fields.push(['Rujukan peristiwa', query.anchors.join(', ')])
    content.append(definitions(fields))
    technical(content, [
      ['Kode relasi', query.relation], ['Operator', query.operator], ['Cakupan', query.coverage],
      ['Batas awal', query.start], ['Batas akhir', query.end],
    ])
  })

  stage(parent, 'Penelusuran sumber', (trace.retrieval?.length ?? 0) + ' potongan sumber ditemukan', content => {
    list(content, trace.retrieval, (row, hit) => {
      row.append(element('h4', 'Potongan ' + hit.rank), element('blockquote', hit.text))
      const link = sourceLink(hit.source_url)
      if (link) row.append(link)
      technical(row, [
        ['ID passage', hit.passage_id], ['Peringkat BM25', hit.bm25_rank],
        ['Peringkat E5', hit.dense_rank], ['Skor RRF', hit.rrf_score.toFixed(4)],
      ])
    }, 'Tidak ada potongan sumber yang ditemukan.')
  }, trace.retrieval === null ? unresolved : null)

  stage(parent, 'Ekstraksi fakta', (trace.extraction?.length ?? 0) + ' kandidat fakta', content => {
    list(content, trace.extraction, candidate, 'Ekstraktor tidak mengusulkan fakta.')
  }, trace.extraction === null ? (trace.retrieval === null ? unresolved : 'Penelusuran tidak menemukan potongan sumber.') : null)

  const reviews = Object.entries(trace.verification)
  const decisions = reviews.flatMap(([, items]) => items)
  const approved = decisions.filter(item => item.approved).length
  stage(parent, 'Verifikasi', approved + ' diterima · ' + (decisions.length - approved) + ' ditolak', content => {
    const names = {initial: 'Verifikasi awal', recovery: 'Pemulihan', partial_time: 'Tanggal parsial'}
    for (const [phase, items] of reviews) {
      content.append(element('h4', names[phase]))
      list(content, items, (row, item) => {
        const primary = [['Keputusan', item.approved ? 'Diterima' : 'Ditolak']]
        if (!item.approved && item.reason) primary.push(['Alasan', display(reviewReasons, item.reason)])
        fact(row, item.fact, primary, [['ID passage', item.fact.source_id], ['Kode alasan', item.reason]])
      }, 'Tidak ada keputusan pada bagian ini.')
    }
  }, !reviews.length ? (trace.retrieval === null ? unresolved : 'Tidak ada klaim yang memerlukan peninjauan tambahan.') : null)

  const reasoning = trace.reasoning
  const reasoningSummary = (reasoning?.facts.length ?? 0) + ' fakta diperiksa' +
    (reasoning?.recovery_attempted ? ' · Pemulihan dijalankan' : '')
  stage(parent, 'Penalaran dan pemulihan', reasoningSummary, content => {
    const fields = [
      ['Sebelum pemulihan', reasoning.before_recovery.join(', ') || 'Belum ada jawaban'],
      ['Sesudah pemulihan', reasoning.after_recovery.join(', ') || 'Belum ada jawaban'],
      ['Pemulihan', reasoning.recovery_attempted ? 'Dijalankan' : 'Dilewati'],
      ['Pemeriksaan tanggal parsial', reasoning.partial_time_attempted ? 'Dijalankan' : 'Dilewati'],
    ]
    if (reasoning.recovery_attempted) fields.push(['Petunjuk jawaban', reasoning.answer_hint || 'Belum ada petunjuk'])
    if (reasoning.source_label) fields.push(['Label sumber', reasoning.source_label])
    if (reasoning.conflicts.length) fields.push(['Konflik', reasoning.conflicts.join(', ')])
    content.append(definitions(fields))

    const raw = []
    if (reasoning.before_unverified) {
      raw.push(['Sebelum fallback belum terverifikasi', reasoning.before_unverified.join(', ') || 'Belum ada jawaban'])
    }
    if (reasoning.source_label_error) raw.push(['Galat label sumber', reasoning.source_label_error])
    if (raw.length) technical(content, raw)

    list(content, reasoning.facts, (row, item) => {
      fact(row, item, [
        ['Kecocokan waktu', display(timeMatches, item.temporal_match)],
        ['Subjek cocok', item.subject_matches ? 'Ya' : 'Tidak'],
        ['Relasi cocok', item.relation_matches ? 'Ya' : 'Tidak'],
      ], [['Kode kecocokan waktu', item.temporal_match]])
    }, 'Tidak ada fakta yang dapat diperiksa.')
    if (reasoning.recovery_extraction.length) {
      content.append(element('h4', 'Kandidat pemulihan'))
      list(content, reasoning.recovery_extraction, candidate, '')
    }
  }, reasoning === null ? unresolved : null)

  stage(parent, 'Jawaban akhir', status + ' · ' + result.evidence.length + ' kutipan', content => {
    content.append(definitions([
      ['Status', status],
      ['Jawaban', result.answers?.length ? result.answers.join(', ') : (result.answer || 'Belum ditemukan')],
      ['Kutipan sumber', result.evidence.length],
    ]))
  })
}
