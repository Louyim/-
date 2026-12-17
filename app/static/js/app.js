// 全站通用工具函数
const COLORS = { high: '#dc2626', mid: '#d97706', low: '#16a34a', primary: '#2563eb', navy: '#0f2742' };
const LEVEL_COLOR = { '高风险': COLORS.high, '中风险': COLORS.mid, '低风险': COLORS.low };
const MODEL_CN = { LogisticRegression: '逻辑回归', RandomForest: '随机森林', XGBoost: 'XGBoost' };

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

const pct = (v, digits = 1) => (v * 100).toFixed(digits) + '%';
const fmt = (v, digits = 4) => (typeof v === 'number' ? v.toFixed(digits) : esc(v));
const modelName = name => MODEL_CN[name] ? `${MODEL_CN[name]}（${name}）` : name;
const riskBadge = level => level ? `<span class="risk-badge risk-${esc(level)}">${esc(level)}</span>` : '-';

async function getJSON(url, options) {
  const r = await fetch(url, options);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || '请求失败');
  return data;
}

function loading(show, text = '处理中，请稍候…') {
  const mask = document.getElementById('loading-mask');
  mask.querySelector('.text').textContent = text;
  mask.classList.toggle('show', show);
}

function toast(text, ok = true) {
  const box = document.getElementById('toast-box');
  const el = document.createElement('div');
  el.className = `toast align-items-center text-bg-${ok ? 'success' : 'danger'} border-0 show mb-2`;
  el.innerHTML = `<div class="d-flex"><div class="toast-body">${esc(text)}</div>
    <button type="button" class="btn-close btn-close-white me-2 m-auto"></button></div>`;
  el.querySelector('button').onclick = () => el.remove();
  box.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

const charts = [];
function chart(id) {
  const c = echarts.init(document.getElementById(id));
  charts.push(c);
  return c;
}
window.addEventListener('resize', () => charts.forEach(c => c.resize()));

function riskPie(id, counts) {
  chart(id).setOption({
    tooltip: { trigger: 'item', formatter: '{b}：{c} 个（{d}%）' },
    legend: { bottom: 0 },
    series: [{
      type: 'pie', radius: ['48%', '72%'], center: ['50%', '45%'],
      label: { formatter: '{b}\n{d}%' },
      data: ['高风险', '中风险', '低风险'].map(k => ({ name: k, value: counts[k], itemStyle: { color: LEVEL_COLOR[k] } }))
    }]
  });
}

function coverageChart(id, curve, hasLabel) {
  const x = curve.map(p => p.module_pct);
  const series = [
    { name: '按风险排序测试（预测估计）', type: 'line', smooth: true, data: curve.map(p => p.estimated),
      itemStyle: { color: '#60a5fa' }, lineStyle: { type: hasLabel ? 'dashed' : 'solid', width: 2 } },
    { name: '随机抽测', type: 'line', data: x, itemStyle: { color: '#94a3b8' }, lineStyle: { type: 'dotted' }, symbol: 'none' },
  ];
  if (hasLabel) {
    series.unshift({ name: '按风险排序测试（实际）', type: 'line', smooth: true, data: curve.map(p => p.actual),
      itemStyle: { color: COLORS.primary }, lineStyle: { width: 3 }, areaStyle: { color: 'rgba(37,99,235,.08)' } });
  }
  chart(id).setOption({
    tooltip: { trigger: 'axis', valueFormatter: v => v + '%' },
    legend: { bottom: 0 },
    grid: { left: 55, right: 20, top: 20, bottom: 70 },
    xAxis: { type: 'category', data: x, name: '已测模块%', nameLocation: 'middle', nameGap: 26, boundaryGap: false },
    yAxis: { type: 'value', max: 100, name: '覆盖缺陷%', nameLocation: 'middle', nameGap: 35 },
    series,
  }, true);
}
