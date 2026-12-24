// Exercise the exported local player without a browser or any network requests.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
const nodes = Object.fromEntries([...html.matchAll(/id="(\w+)"/g)].map(m=>[m[1],{}]));
let call;
const context = vm.createContext({
  document:{getElementById:id=>nodes[id],addEventListener(){}},
  performance:{now:()=>0},requestAnimationFrame:fn=>{call=fn;return 1},cancelAnimationFrame(){}
});
vm.runInContext(script,context);
const data=vm.runInContext('data',context);
assert.equal(data.frames.length,data.stop-data.start+1);
assert.ok(data.frames.every(x=>x.startsWith('/9j/')));
assert.equal(nodes.status.textContent,'Before the warning');
nodes.play.onclick();
assert.equal(nodes.play.textContent,'Pause');
const offset=data.start/data.fps;
call((data.frame-offset)*1000);
assert.equal(nodes.status.textContent,'Before the warning');
call((data.warning-offset+.001)*1000);
assert.equal(nodes.status.className,'alert');
call((data.stop/data.fps-offset+1)*1000);
assert.equal(nodes.play.textContent,'Replay');
assert.ok(nodes.image.src.endsWith(data.frames.at(-1)));
nodes.play.onclick();
assert.ok(nodes.image.src.endsWith(data.frames[0]));
nodes.seek.value=data.warning-.01;
nodes.seek.oninput();
assert.equal(nodes.play.textContent,'Play');
assert.equal(nodes.status.className,'');
console.log('Replay state checks passed',data.frames.length,nodes.lead.textContent);
