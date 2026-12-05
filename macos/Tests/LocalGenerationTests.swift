import Foundation
@main struct LocalGenerationTests {
 @MainActor static func main() async throws {
  let fixture=URL(fileURLWithPath:CommandLine.arguments[1]);let object=try JSONSerialization.jsonObject(with:Data(contentsOf:fixture)) as! [String:Any]
  let directory=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer{try? FileManager.default.removeItem(at:directory)}
  let s=Workspace(supportOverride:directory)
  s.localGeneration.backend="Saved peers";s.localGeneration.python=object["python"] as! String;s.localGeneration.model=object["model"] as! String
  s.localGeneration.threads="1";s.localGeneration.timeout="1";s.p.tokens="2";s.inferenceSession.draft="Hi"
  for item in object["peers"] as! [[String:Any]] {
   let invitation=try PeerInvitation.decode(JSONSerialization.data(withJSONObject:item["invitation"]!))
   let id=try s.peerStore.add(invitation);try s.peerStore.credentials(id,ca:item["caPath"] as! String,identity:item["identityPath"] as! String)
   s.localGeneration.selected.append(id);s.peerPasswords[id]=item["password"] as? String
  }
  func wait() async throws {for _ in 0..<400{if !s.busy{return};try await Task.sleep(nanoseconds:100_000_000)};fatalError("Local request timed out")}
  s.generateWithPeers("chat");assert(s.error.isEmpty,s.error);try await wait()
  assert(s.inferenceSession.jobs.last?.state=="Complete",s.inferenceSession.jobs.last?.text ?? s.error)
  assert(s.inferenceSession.messages.count==2 && s.peerPasswords.isEmpty)
  assert(s.inferenceSession.jobs.last!.details.contains("saved_peers"))
  let saved=String(data:try Data(contentsOf:directory.appendingPathComponent("inference.json")),encoding:.utf8)!
  assert(!saved.contains("test-secret") && !saved.contains("password"))
  s.saveLocalGeneration();let restored=Workspace(supportOverride:directory)
  assert(restored.localGeneration.backend=="Saved peers" && restored.inferenceSession.messages.count==2)
  s.inferenceSession.completionPrompt="Hi"
  for id in s.localGeneration.selected{s.peerPasswords[id]="test-secret"}
  s.generateWithPeers("completion");assert(s.error.isEmpty,s.error);try await wait()
  assert(s.inferenceSession.jobs.last?.state=="Complete",s.inferenceSession.jobs.last?.text ?? "")
  for id in s.localGeneration.selected{s.peerPasswords[id]="test-secret"}
  s.generateWithPeers("completion");s.cancelLocalGeneration();try await wait()
  assert(s.inferenceSession.jobs.last?.state=="Cancelled",s.inferenceSession.jobs.last?.state ?? "")
  let old=try JSONSerialization.data(withJSONObject:["id":"old","mode":"completion","output":"/tmp/old","host":"host","user":"user","jobID":"1","state":"Complete","text":"ok","details":"","prompt":"p","requestJSON":"{}"])
  let oldJob=try JSONDecoder().decode(InferenceJob.self,from:old);assert(oldJob.backend==nil)
  print("Native local generation passed: chat, completion, history, secret exclusion, settings, cancellation and legacy history compatibility.")
 }
}
