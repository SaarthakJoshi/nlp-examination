const pptxgen = require('pptxgenjs');
const fs = require('fs');
const { applyTheme } = require('/root/.claude/skills/synced/f5036738-cdc9-47ef-8222-9d957d849387_89372e87-35e9-44d0-8d44-1773f043904f/pptx/scripts/apply_theme.js');
const R = process.argv[2];
const ev = JSON.parse(fs.readFileSync(R + '/eval_results.json'));
const ex = JSON.parse(fs.readFileSync(R + '/experiments.json'));
const br = JSON.parse(fs.readFileSync(R + '/build_report.json'));
const qc = JSON.parse(fs.readFileSync(R + '/query_classifier.json'));
let lg = null; try { lg = JSON.parse(fs.readFileSync(R + '/langgraph_check.json')); } catch (e) {}
const THEME = { name: 'FinInvestigator', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: { dk1: '1B1F2A', lt1: 'FFFFFF', dk2: '0F3D3E', lt2: 'EEF3F2', accent1: '0F766E', accent2: 'E0A100', accent3: 'B4413C',
            accent4: '5B7083', accent5: '14B8A6', accent6: '94A3B8', hlink: '0F766E', folHlink: '5B7083' } };
const HX = THEME.colors;
const pres = new pptxgen(); pres.layout = 'LAYOUT_WIDE';
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = 'FinInvestigator - NLP Examination WS2026'; pres.author = 'Saarthak Joshi';
const C = pres.SchemeColor;
pres.defineSlideMaster({ title: 'DARK', background: { color: HX.dk2 },
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.7, y: 2.2, w: 11.9, h: 1.4, fontSize: 48, bold: true, color: C.background1, align: 'left' }, text: '' } }] });
pres.defineSlideMaster({ title: 'CONTENT', background: { color: HX.lt1 },
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 28, bold: true, color: C.text2, align: 'left', valign: 'middle' }, text: '' } }],
  slideNumber: { x: 12.4, y: 7.0, fontSize: 10, color: C.accent4 } });
const pct = v => (v == null ? 'n/a' : Math.round(v * 100) + '%');
const A = ev.answers, full = A.full_system, st = br.store;
function card(s, x, y, w, h, big, label, color) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, rectRadius: 0.12, line: { color: C.background2 } });
  s.addText(String(big), { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h * 0.55, fontSize: 36, bold: true, color: color || C.accent1, margin: 0, isTextBox: true, fontFace: THEME.headFontFace });
  s.addText(label, { x: x + 0.2, y: y + h * 0.62, w: w - 0.4, h: h * 0.33, fontSize: 14, color: C.text1, margin: 0, valign: 'top', isTextBox: true });
}
const axis = { catAxisLabelColor: HX.dk1, valAxisLabelColor: HX.accent4, catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt',
  dataLabelFontFace: '+mn-lt', titleFontFace: '+mn-lt', catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontSize: 11,
  valGridLine: { color: 'E2E8F0', size: 0.5 }, catGridLine: { style: 'none' }, showLegend: false, showValue: true, dataLabelColor: HX.dk1 };

// 1 Title
pres.addSection({ title: 'Introduction' });
let s = pres.addSlide({ masterName: 'DARK', sectionTitle: 'Introduction' });
s.addText('FinInvestigator', { placeholder: 'title' });
s.addText('An intelligent multi-document investigation system for financial filings', { x: 0.7, y: 3.6, w: 11.5, h: 0.6, fontSize: 22, color: C.accent5, isTextBox: true });
s.addText('Saarthak Joshi  ·  NLP Examination WS 2026  ·  SRH University', { x: 0.7, y: 6.3, w: 11.5, h: 0.4, fontSize: 14, color: C.background2, isTextBox: true });
s.addNotes('Goal: answer analyst questions across heterogeneous SEC filings with traceable evidence, typed contradictions and abstention when evidence is missing. CPU-only laptop.');

// 2 Problem and data
pres.addSection({ title: 'System' });
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'System' });
s.addText('Most "contradictions" across filings are not real', { placeholder: 'title' });
s.addText([
  { text: 'Corpus: SEC EDGAR (public domain) for Microsoft, Activision Blizzard, Broadcom, VMware, NVIDIA, Apple — linked by two acquisitions', options: { bullet: true, breakLine: true } },
  { text: 'Four source types: 10-K and 10-Q (HTML), earnings releases (text), XBRL facts (JSON); PDF / DOCX / CSV via upload', options: { bullet: true, breakLine: true } },
  { text: 'Differences usually come from period, entity, scope (GAAP vs non-GAAP), terminology or restatement', options: { bullet: true, breakLine: true } },
  { text: 'Real example: Apple CEO is Tim Cook in the June 2026 10-Q but John Ternus in the FY2026 10-K — a period change, not a conflict', options: { bullet: true } }],
  { x: 0.6, y: 1.45, w: 6.6, h: 4.8, fontSize: 16, color: C.text1, paraSpaceAfter: 10, valign: 'top', isTextBox: true });
card(s, 7.6, 1.5, 2.4, 1.6, br.n_files, 'source documents');
card(s, 10.3, 1.5, 2.4, 1.6, st.chunks.toLocaleString('en-US'), 'indexed chunks');
card(s, 7.6, 3.35, 2.4, 1.6, st.facts.toLocaleString('en-US'), 'numeric facts');
card(s, 10.3, 3.35, 2.4, 1.6, st.relations, 'extracted relations');
card(s, 7.6, 5.2, 5.1, 1.6, ev.n_queries + ' test questions', 'ground truth cross-checked against the filings', C.accent2);
s.addNotes('Data acquisition with full provenance (URL, accession, SHA-256). Incremental add of one document: ' + br.incremental_test.seconds + ' s with identical BM25 scores vs a full rebuild.');

// 3 Architecture
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'System' });
s.addText('Pipeline orchestrated as a LangGraph state graph', { placeholder: 'title' });
const steps = [['Ingest', 'loaders · MinHash dedup · doc-type classifier · NER / relations / facts'],
  ['Index', 'BM25 & TF-IDF (from scratch) · LSA · MiniLM dense + IVF · knowledge graph'],
  ['Plan', 'fine-tuned BERT query types · decomposition: fact grid, bridge chain, relation'],
  ['Retrieve', 'adaptive router → weighted RRF + company/period filters (LangChain retrievers)'],
  ['Verify', 'numeric/entity/period grounding + NLI · retry with wider k · abstain'],
  ['Answer', 'facts with citations · inferences · typed conflicts · missing info · uncertainty']];
steps.forEach((t, i) => {
  const x = 0.6 + i * 2.06;
  s.addShape(pres.shapes.OVAL, { x: x + 0.6, y: 1.55, w: 0.65, h: 0.65, fill: { color: i === 4 ? C.accent2 : C.accent1 }, line: { color: C.background1 } });
  s.addText(String(i + 1), { x: x + 0.6, y: 1.55, w: 0.65, h: 0.65, fontSize: 18, bold: true, color: C.background1, align: 'center', valign: 'middle', margin: 0, isTextBox: true });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.45, w: 1.88, h: 2.9, fill: { color: C.background2 }, rectRadius: 0.1, line: { color: C.background2 } });
  s.addText(t[0], { x: x + 0.12, y: 2.55, w: 1.64, h: 0.45, fontSize: 17, bold: true, color: C.text2, margin: 0, isTextBox: true, fontFace: THEME.headFontFace });
  s.addText(t[1], { x: x + 0.12, y: 3.05, w: 1.64, h: 2.2, fontSize: 14, color: C.text1, margin: 0, valign: 'top', isTextBox: true });
});
s.addText('LangGraph state graph: verify → retry loop and per-sub-question iteration are explicit edges' +
  (lg ? `; identical answers to the plain loop on ${lg.identical_answers}/${lg.queries} questions` : ''),
  { x: 0.6, y: 5.75, w: 12.1, h: 0.8, fontSize: 15, italic: true, color: C.accent1, isTextBox: true });
s.addNotes('Example bridge question: "Who is the CEO of the company that acquired VMware?" -> S1 acquired(?, VMware) = Broadcom -> S2 CEO of Broadcom = Hock Tan.');

// 4 Retrieval + classifier
pres.addSection({ title: 'Results' });
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Fused retrieval beats any single retriever', { placeholder: 'title' });
const strat = ['bm25', 'tfidf', 'lsa', 'dense', 'graph', 'hybrid_rrf', 'adaptive'].filter(k => ev.retrieval[k]);
s.addChart(pres.charts.BAR, [{ name: 'MRR@10', labels: strat.map(k => k.replace('_rrf', ' RRF')), values: strat.map(k => ev.retrieval[k]['mrr@10']) }],
  { x: 0.6, y: 1.4, w: 7.4, h: 5.2, barDir: 'col', chartColors: [HX.accent1], showTitle: true, title: 'MRR@10 on test questions', titleFontSize: 14, titleColor: HX.dk1,
    dataLabelPosition: 'outEnd', dataLabelFormatCode: '0.00', valAxisMinVal: 0, ...axis });
const best = qc.models[qc.selected_model] || {};
s.addText([
  { text: 'Router', options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: 'Query-type probabilities set retriever weights; fused with weighted RRF', options: { fontSize: 14, breakLine: true } },
  { text: ' ', options: { fontSize: 8, breakLine: true } },
  { text: 'Fine-tuned query classifier', options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: `${qc.selected_model}: micro-F1 ${best.handwritten_eval ? best.handwritten_eval.micro_f1 : 'n/a'} on hand-written questions (rules ${qc.models.rules.handwritten_eval.micro_f1}, TF-IDF ${qc.models['tfidf-logreg'].handwritten_eval.micro_f1})`, options: { fontSize: 14, breakLine: true } },
  { text: ' ', options: { fontSize: 8, breakLine: true } },
  { text: 'Metadata filters matter', options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: `Adaptive MRR ${ev.retrieval.adaptive['mrr@10']} vs ${ev.retrieval.adaptive_no_metadata['mrr@10']} without company/period filters`, options: { fontSize: 14 } }],
  { x: 8.4, y: 1.5, w: 4.4, h: 5.0, valign: 'top', color: C.text1, isTextBox: true });
s.addNotes('Hybrid RRF and adaptive have the best MRR. Graph alone is weak overall but is used only for relational questions. The TF-IDF baseline matches the transformer on this easy, template-like label set: reported honestly.');

// 5 Answer quality
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Multi-step decomposition drives accuracy', { placeholder: 'title' });
const cfgs = [['full_system', 'Full system'], ['baseline_dense_single_pass', 'Dense RAG baseline'], ['baseline_bm25_single_pass', 'BM25 RAG baseline'],
  ['ablation_no_decomposition', 'No decomposition'], ['ablation_no_verification', 'No verification']].filter(c => A[c[0]]);
s.addChart(pres.charts.BAR, [{ name: 'Accuracy', labels: cfgs.map(c => c[1]).reverse(), values: cfgs.map(c => A[c[0]].accuracy).reverse() }],
  { x: 0.6, y: 1.4, w: 7.4, h: 5.2, barDir: 'bar', chartColors: [HX.accent1], showTitle: true, title: 'Answer accuracy, test questions', titleFontSize: 14, titleColor: HX.dk1,
    dataLabelPosition: 'outEnd', dataLabelFormatCode: '0%', valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: '0%', ...axis });
card(s, 8.4, 1.5, 4.3, 1.55, pct(full.precision_when_answered), 'precision when the system answers');
const vf = ev.verifier.full_verifier;
card(s, 8.4, 3.25, 4.3, 1.55, pct(vf.precision_supported), 'verifier precision on gold + perturbed claims', C.accent2);
card(s, 8.4, 5.0, 4.3, 1.55, pct(ev.answers.full_system.by_category.unanswerable), 'unanswerable questions correctly refused', C.accent3);
s.addNotes('Without decomposition accuracy falls sharply: answers need combined evidence. Verifier: wrong value / period / company claims are rejected. Mean latency ' + Math.round(full.latency_ms_mean) + ' ms per question on a CPU laptop.');

// 6 Failures, resources, conclusion
pres.addSection({ title: 'Conclusion' });
s = pres.addSlide({ masterName: 'DARK', sectionTitle: 'Conclusion' });
s.addText('What works, what fails, what I would do next', { x: 0.6, y: 0.4, w: 12.1, h: 0.9, fontSize: 32, bold: true, color: C.background1, isTextBox: true, fontFace: THEME.headFontFace });
const fa = ev.failure_analysis;
const cols = [['Works', ['Typed contradictions: period, scope, restatement, genuine', 'Bridge and comparison questions with cited evidence', 'Abstains on entities and periods outside the corpus']],
  ['Fails (' + fa.n_failures + ' of ' + ev.n_queries + ' test questions)', ['Text-only figures: NVIDIA Data Center segment revenue, employee count', 'No XBRL tag and no clean prose pattern for them', 'First run: NLI veto rejected correct claims (0.84) — fixed via experiment E7']],
  ['Resource choices', [`Exact search: ${ex.E4_exact_vs_ivf.exact_ms_per_query} ms at 4.5k vectors; IVF pays off from ~100k`, 'Template NLG instead of a 0.5B LLM (10–16 s, fewer verified sentences)', 'NLI-small chosen in E7: accepts all gold claims']]];
cols.forEach((c, i) => {
  const x = 0.6 + i * 4.15;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 3.9, h: 3.6, fill: { color: '17504F' }, rectRadius: 0.12, line: { color: '17504F' } });
  s.addText(c[0], { x: x + 0.25, y: 1.8, w: 3.4, h: 0.5, fontSize: 19, bold: true, color: i === 1 ? C.accent2 : C.accent5, margin: 0, isTextBox: true });
  s.addText(c[1].map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < c[1].length - 1 } })),
    { x: x + 0.25, y: 2.45, w: 3.45, h: 2.9, fontSize: 14, color: C.background1, valign: 'top', paraSpaceAfter: 8, margin: 0, isTextBox: true });
});
s.addText('Next: table-cell fact extraction for segment figures, learned relation extraction, more companies', { x: 0.6, y: 5.6, w: 12.1, h: 0.5, fontSize: 16, italic: true, color: C.background2, isTextBox: true });
s.addNotes('Main failures: text-only figures (segment revenue, employees) and relations phrased unusually. Evaluation bias: XBRL is both ground truth source and a look-up source; ablation without structured look-up and text-only questions quantify this.');
(async () => { await pres.writeFile({ fileName: 'FinInvestigator_presentation.pptx' }); await applyTheme('FinInvestigator_presentation.pptx', THEME); console.log('ok'); })();
