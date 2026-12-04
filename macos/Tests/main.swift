import Foundation
import AppKit
@main struct NativeTests {
 @MainActor static func main() throws {
  assert(quote("a'b")=="'a'\\''b'")
  assert(!valid("x\n#SBATCH --x","^[A-Za-z0-9_-]+$"))
  let dir=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer{try? FileManager.default.removeItem(at:dir)}
  let s=Workspace(supportOverride:dir)
  s.p.user="testuser";s.p.account="test_allocation";s.p.root="/projects/test/rogue";s.p.data="/scratch/test/data"
  for action in ["Install","Prepare corpus","Train","Merge workers","Calibrate CAA","Generate","Evaluate","Test TLS"] {
   s.prepare(action);assert(s.error.isEmpty,"\(action): \(s.error)");assert(s.script.contains("#SBATCH --gres=gpu:1"));assert(s.script.contains("set -euo pipefail"))
   let path=dir.appendingPathComponent("test.sh");try s.script.write(to:path,atomically:true,encoding:.utf8)
   let process=Process();process.executableURL=URL(fileURLWithPath:"/bin/bash");process.arguments=["-n",path.path];try process.run();process.waitUntilExit();assert(process.terminationStatus==0)
  }
  s.p.phase="Independent worker";s.p.branch="2";s.prepare("Train");assert(s.script.contains("branch-2.bin"));assert(s.script.contains("'--branch' '2'"));assert(s.script.contains("'--init'"))
  s.inferenceSession.draft="Hello 'world' $(whoami)";s.prepareInference("chat")
  assert(s.error.isEmpty);assert(s.script.contains("'infer-file'"));assert(s.inferenceSession.jobs.last?.state=="Prepared")
  let job=s.inferenceSession.jobs.last!;let data=job.requestJSON.data(using:.utf8)!;let request=try JSONSerialization.jsonObject(with:data) as! [String:Any]
  assert(request["mode"] as? String == "chat");s.discardInference(job.id);s.newChat();assert(s.inferenceSession.messages.isEmpty)
  s.prepareInference("completion");assert(s.error.isEmpty);s.saveInference()
  let restored=Workspace(supportOverride:dir);assert(restored.inferenceSession.jobs.count==2)
  s.p.account="bad\n#SBATCH --other";do{try s.resources();fatalError("accepted directive injection")}catch{}
  print("Native script-generation checks passed: eight workflows, branch routing, quoting and resource validation.")
 }
}
