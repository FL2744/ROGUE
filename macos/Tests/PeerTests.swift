import Foundation
@main struct PeerTests {
 @MainActor static func main() async throws {
  let dir=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer{try? FileManager.default.removeItem(at:dir)}
  let invitation=PeerInvitation(name:"Test worker",endpoint:"https://localhost:8443/",modelVersion:String(repeating:"a",count:64),worker:2,certificateSHA256:String(repeating:"b",count:64))
  var ipv6=invitation;ipv6.endpoint="https://[::1]:8443/";let ip=try ipv6.validated();assert(ip.endpoint=="https://[::1]:8443")
  let data=try invitation.encoded();let decoded=try PeerInvitation.decode(data)
  assert(decoded.endpoint=="https://localhost:8443")
  let store=PeerStore(directory:dir);let id=try store.add(decoded);let duplicate=try store.add(decoded);assert(duplicate==id)
  try store.credentials(id,ca:"/private/ca.crt",identity:"/private/client.p12")
  let restored=PeerStore(directory:dir);assert(restored.peers.count==1 && restored.peers[0].caPath=="/private/ca.crt")
  assert(restored.checks.isEmpty)
  let exported=try restored.peers[0].invitation.encoded();assert(!String(data:exported,encoding:.utf8)!.contains("/private"))
  for endpoint in ["http://localhost:8443","https://user:pass@localhost","https://localhost/path","https://localhost?x=1","https://localhost#x","https://localhost:0"] {
   var invalid=invitation;invalid.endpoint=endpoint
   do{_ = try invalid.validated();fatalError("accepted \(endpoint)")}catch{}
  }
  var altered=decoded;altered.certificateSHA256=String(repeating:"c",count:64)
  do{_ = try store.add(altered);fatalError("silently replaced peer")}catch{}
  var fields=try JSONSerialization.jsonObject(with:data) as! [String:Any];fields["privateKey"]="secret"
  do{_ = try PeerInvitation.decode(JSONSerialization.data(withJSONObject:fields));fatalError("accepted credential field")}catch{}
  let health=try JSONSerialization.data(withJSONObject:["role":"worker","worker":2,"version":decoded.modelVersion,"tls":"TLSv1.3"])
  let checked=try PeerProbe.validate(health,status:200,invitation:decoded);assert(checked.available)
  for code in [301,403,503] {do{_ = try PeerProbe.validate(health,status:code,invitation:decoded);fatalError("accepted HTTP error")}catch{}}
  try store.remove(id);assert(PeerStore(directory:dir).peers.isEmpty)
  print("Peer unit checks passed: schema, origin validation, duplicate/conflict handling, persistence, secret-free export, status validation, removal.")
  if CommandLine.arguments.count>1 {
   let root=URL(fileURLWithPath:CommandLine.arguments[1]);let live=try PeerInvitation.decode(Data(contentsOf:root.appendingPathComponent("invitation.json")))
   func peer(_ i:PeerInvitation,_ identity:String="context")->SavedPeer {SavedPeer(invitation:i,caPath:root.appendingPathComponent("certs/ca.crt").path,identityPath:root.appendingPathComponent("certs/\(identity).p12").path)}
   let good=try await PeerProbe(peer:peer(live),password:"test-only").run();assert(good.available)
   var wrongPin=live;wrongPin.certificateSHA256=String(repeating:"0",count:64)
   var wrongVersion=live;wrongVersion.modelVersion=String(repeating:"0",count:64)
   var wrongWorker=live;wrongWorker.worker=3
   var offline=live;offline.endpoint="https://localhost:1"
   for (label,p) in [("pin",peer(wrongPin)),("version",peer(wrongVersion)),("worker ID",peer(wrongWorker)),("unauthorized identity",peer(live,"unauthorized")),("offline",peer(offline))] {
    do{_ = try await PeerProbe(peer:p,password:"test-only").run();fatalError("accepted bad \(label)")}catch{print("Rejected \(label): \(error.localizedDescription)")}
   }
   do{_ = try PeerProbe(peer:peer(live),password:"wrong");fatalError("accepted wrong PKCS12 password")}catch{}
   print("Native mTLS integration passed against the real Python worker.")
  }
 }
}
