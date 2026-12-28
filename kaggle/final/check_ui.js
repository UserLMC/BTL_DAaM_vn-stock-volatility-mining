// Minimal DOM fixture for the offline report importer. No server or live feeds.
const fs = require('node:fs'), assert = require('node:assert/strict'), vm = require('node:vm');
const dir = __dirname + '/../../dashboard/web/';
const html = fs.readFileSync(dir+'index.html','utf8');
const app = fs.readFileSync(dir+'app.js','utf8');
const data = fs.readFileSync(0,'utf8');
const nodes = {};
function make() {
  return {value:'',hidden:true,replaceChildren(...items) {this.children=items;},
          insertCell(){const cell={};(this.cells ||= []).push(cell);return cell;}};
}
function field(name) {
  const key='risk-'+name;
  assert.ok(html.includes('id="'+key+'"'));
  return nodes[key] ||= make();
}
const context={document:{getElementById:key=>field(key.slice(5)),createElement:make,
  addEventListener:(_,fn)=>fn()},Option:function(text,value){this.text=text;this.value=value;}};
vm.runInNewContext(app.slice(app.indexOf('function setupRiskReport()')),context);
async function load(x) {
  field('file').files=[{size:x.length,text:async()=>x}];
  await field('file').onchange();
}
(async()=>{
  const input = JSON.parse(data);
  assert.equal(input.schema, 'vie-final-1');
  assert.equal(input.decision.simulated, true);
  await load(data);
  assert.ok(field('report').hidden);
  input.decision.simulated = false;
  await load(JSON.stringify(input));
  assert.equal(field('report').hidden,false);
  assert.equal(field('period').value,'2026');
  assert.equal(field('control').value,'P1');
  assert.equal(field('rows').children.length,43);
  for(const [key,value] of [['period','2025'],['cohort','study'],['scenario','lots1000'],['control','P6_COST']]){
    field(key).value=value;
    field(key).onchange();
    assert.equal(field(key).value,value);
  }
  assert.ok(field('context').textContent.includes('P6_COST'));
  assert.equal(field('rows').children.find(r=>r.className==='risk-selected').cells[0].textContent,'P6_COST');
  assert.ok(field('context').textContent.includes('1 tỷ'));
  assert.ok(field('context').textContent.includes('T+3'));
  await load('{}');
  assert.ok(field('report').hidden);
  console.log('PASS: Dashboard file loading, filters, reference choice and invalid input');
})().catch(e=>{console.error(e);process.exitCode=1});
