import Foundation
import Security
import CryptoKit
import SwiftUI
import AppKit

// Invitations are public metadata. Credentials and check results are never exported.
struct PeerInvitation: Codable, Equatable {
 var format = "rogue-peer-v1"
 var name:String
 var endpoint:String
 var modelVersion:String
 var worker:Int
 var certificateSHA256:String
 var repository:String = ""
 var revision:String = ""
 func validated() throws -> PeerInvitation {
  guard format == "rogue-peer-v1", !name.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty, name.count <= 100,
   !name.unicodeScalars.contains(where: {CharacterSet.controlCharacters.contains($0)}),
   let u=URLComponents(string:endpoint),u.scheme == "https",let host=u.host,!host.isEmpty,
   u.user == nil,u.password == nil,u.query == nil,u.fragment == nil,["","/"].contains(u.path),
   u.port == nil || (1...65535).contains(u.port!),endpoint.count <= 2048,
   modelVersion.range(of:"^[0-9a-f]{64}$",options:.regularExpression) != nil,
   certificateSHA256.range(of:"^[0-9a-f]{64}$",options:.regularExpression) != nil,
   (0...1023).contains(worker) else {throw PeerError.message("Use an HTTPS origin, a model version and certificate SHA-256 (64 lowercase hex digits), and a valid worker ID.")}
  if !repository.isEmpty {
   guard let r=URLComponents(string:repository),r.scheme == "https",r.host == "huggingface.co",r.user == nil,r.password == nil,r.query == nil,r.fragment == nil,
    revision.range(of:"^[0-9a-f]{40}$",options:.regularExpression) != nil,repository.count <= 2048 else {throw PeerError.message("Artifact links must use huggingface.co and an exact 40-character commit revision.")}
  } else if !revision.isEmpty {throw PeerError.message("A revision needs a repository URL.")}
  var origin=u;origin.path="";origin.host=host.lowercased();if origin.port==443{origin.port=nil}
  guard let normalized=origin.url,normalized.host != nil else {throw PeerError.message("Invalid HTTPS origin.")}
  var result=self;result.endpoint=normalized.absoluteString
  return result
 }
 static func decode(_ data:Data) throws -> PeerInvitation {
  guard data.count <= 16384,let object=try JSONSerialization.jsonObject(with:data) as? [String:Any],
   Set(object.keys)==Set(["format","name","endpoint","modelVersion","worker","certificateSHA256","repository","revision"]) else {throw PeerError.message("Invalid invitation: use a ROGUE invitation under 16 KB containing public fields only.")}
  return try JSONDecoder().decode(Self.self,from:data).validated()
 }
 func encoded() throws -> Data {let encoder=JSONEncoder();encoder.outputFormatting=[.prettyPrinted,.sortedKeys];return try encoder.encode(validated())}
}
enum PeerError:LocalizedError {case message(String);var errorDescription:String? {if case .message(let s)=self{return s};return nil}}
struct SavedPeer:Codable,Identifiable {
 var id=UUID()
 var invitation:PeerInvitation
 var caPath="",identityPath=""
}
struct PeerCheck:Equatable {
 var available:Bool
 var detail:String
 var checkedAt=Date()
}
func peerCertificate(_ data:Data) throws -> SecCertificate {
 var der=data
 if let pem=String(data:data,encoding:.utf8),pem.contains("-----BEGIN CERTIFICATE-----") {
  let parts=pem.components(separatedBy:"-----BEGIN CERTIFICATE-----")
  guard parts.count==2,let body=parts[1].components(separatedBy:"-----END CERTIFICATE-----").first,
   let decoded=Data(base64Encoded:body.components(separatedBy:.whitespacesAndNewlines).joined()) else {throw PeerError.message("Choose one PEM or DER certificate.")}
  der=decoded
 }
 guard let cert=SecCertificateCreateWithData(nil,der as CFData) else {throw PeerError.message("Invalid certificate file.")};return cert
}
func peerFingerprint(_ cert:SecCertificate)->String {SHA256.hash(data:SecCertificateCopyData(cert) as Data).map{String(format:"%02x",$0)}.joined()}

// Native TLS client; no Python runtime is required on the Mac for availability checks.
final class PeerProbe:NSObject,URLSessionDataDelegate,@unchecked Sendable {
 let invitation:PeerInvitation,ca:SecCertificate,identity:SecIdentity
 var continuation:CheckedContinuation<PeerCheck,Error>?
 var session:URLSession?,response:HTTPURLResponse?,body=Data(),failure:Error?
 init(peer:SavedPeer,password:String) throws {
  invitation=try peer.invitation.validated()
  ca=try peerCertificate(Data(contentsOf:URL(fileURLWithPath:peer.caPath)))
  let p12=try Data(contentsOf:URL(fileURLWithPath:peer.identityPath));var items:CFArray?
  let result=SecPKCS12Import(p12 as CFData,[kSecImportExportPassphrase as String:password,kSecImportToMemoryOnly as String:true] as CFDictionary,&items)
  guard result==errSecSuccess,let entries=items as? [[String:Any]],let first=entries.first,let value=first[kSecImportItemIdentity as String] else {throw PeerError.message("Cannot load the client PKCS#12 identity. Check its password and certificate.")}
  identity=value as! SecIdentity
 }
 func run() async throws -> PeerCheck {
  try await withCheckedThrowingContinuation { c in
   continuation=c
   let config=URLSessionConfiguration.ephemeral
   config.tlsMinimumSupportedProtocolVersion = .TLSv13;config.tlsMaximumSupportedProtocolVersion = .TLSv13
   config.timeoutIntervalForRequest=8;config.timeoutIntervalForResource=10
   config.urlCache=nil;config.httpCookieStorage=nil;config.urlCredentialStorage=nil
   let queue=OperationQueue();queue.maxConcurrentOperationCount=1
   let s=URLSession(configuration:config,delegate:self,delegateQueue:queue);session=s
   var request=URLRequest(url:URL(string:invitation.endpoint+"/health")!)
   request.httpMethod="POST";request.setValue("application/json",forHTTPHeaderField:"Content-Type")
   request.httpBody=try? JSONSerialization.data(withJSONObject:["request_id":UUID().uuidString,"timestamp":Date().timeIntervalSince1970,"version":invitation.modelVersion])
   s.dataTask(with:request).resume()
  }
 }
 func urlSession(_ session:URLSession,didReceive challenge:URLAuthenticationChallenge,completionHandler:@escaping(URLSession.AuthChallengeDisposition,URLCredential?)->Void) {
  switch challenge.protectionSpace.authenticationMethod {
  case NSURLAuthenticationMethodServerTrust:
   guard let trust=challenge.protectionSpace.serverTrust else {completionHandler(.cancelAuthenticationChallenge,nil);return}
   SecTrustSetPolicies(trust,SecPolicyCreateSSL(true,challenge.protectionSpace.host as CFString))
   SecTrustSetAnchorCertificates(trust,[ca] as CFArray);SecTrustSetAnchorCertificatesOnly(trust,true)
   SecTrustSetNetworkFetchAllowed(trust,false)
   var error:CFError?
   guard SecTrustEvaluateWithError(trust,&error),let chain=SecTrustCopyCertificateChain(trust) as? [SecCertificate],let leaf=chain.first,
    peerFingerprint(leaf)==invitation.certificateSHA256 else {
    failure=PeerError.message("Certificate verification failed: check the trusted CA, hostname, expiry and invitation fingerprint.")
    completionHandler(.cancelAuthenticationChallenge,nil);return
   }
   completionHandler(.useCredential,URLCredential(trust:trust))
  case NSURLAuthenticationMethodClientCertificate:
   guard challenge.previousFailureCount==0 else {completionHandler(.cancelAuthenticationChallenge,nil);return}
   completionHandler(.useCredential,URLCredential(identity:identity,certificates:nil,persistence:.none))
  default:completionHandler(.cancelAuthenticationChallenge,nil)
  }
 }
 func urlSession(_ session:URLSession,task:URLSessionTask,willPerformHTTPRedirection response:HTTPURLResponse,newRequest request:URLRequest,completionHandler:@escaping(URLRequest?)->Void) {completionHandler(nil)}
 func urlSession(_ session:URLSession,dataTask:URLSessionDataTask,didReceive response:URLResponse,completionHandler:@escaping(URLSession.ResponseDisposition)->Void) {
  self.response=response as? HTTPURLResponse
  guard response.expectedContentLength <= 16384 else {failure=PeerError.message("Health response exceeds 16 KB.");completionHandler(.cancel);return};completionHandler(.allow)
 }
 func urlSession(_ session:URLSession,dataTask:URLSessionDataTask,didReceive data:Data) {
  guard body.count+data.count <= 16384 else {failure=PeerError.message("Health response exceeds 16 KB.");dataTask.cancel();return};body.append(data)
 }
 func urlSession(_ session:URLSession,task:URLSessionTask,didCompleteWithError error:Error?) {
  defer {session.invalidateAndCancel();self.session=nil;continuation=nil}
  if let e=failure ?? error {continuation?.resume(throwing:e);return}
  do {continuation?.resume(returning:try Self.validate(body,status:response?.statusCode ?? 0,invitation:invitation))}
  catch {continuation?.resume(throwing:error)}
 }
 static func validate(_ data:Data,status:Int,invitation:PeerInvitation) throws -> PeerCheck {
  guard status==200 else {throw PeerError.message(status==503 ? "Peer is busy or unavailable (HTTP 503).":status==403 ? "Client identity is not authorized by this peer (HTTP 403).":"Health check failed (HTTP \(status)).")}
  struct Health:Decodable {let role:String,worker:Int,version:String,tls:String}
  let h=try JSONDecoder().decode(Health.self,from:data)
  guard h.role=="worker",h.worker==invitation.worker,h.version==invitation.modelVersion,h.tls=="TLSv1.3" else {throw PeerError.message("Incompatible peer: role, worker ID, model version or TLS declaration differs from the invitation.")}
  return PeerCheck(available:true,detail:"Available · identity and model matched")
 }
}

@MainActor final class PeerStore:ObservableObject {
 @Published var peers:[SavedPeer]=[]
 @Published var checks:[UUID:PeerCheck]=[:]
 @Published var checking:Set<UUID>=[]
 @Published var error=""
 let file:URL
 init(directory:URL) {
  file=directory.appendingPathComponent("peers.json")
  do {if FileManager.default.fileExists(atPath:file.path){peers=try JSONDecoder().decode([SavedPeer].self,from:Data(contentsOf:file));for peer in peers {_ = try peer.invitation.validated()}}}
  catch {self.error="Could not load saved peers: \(error.localizedDescription)";peers=[]}
 }
 func persist(_ values:[SavedPeer]) throws {
  try FileManager.default.createDirectory(at:file.deletingLastPathComponent(),withIntermediateDirectories:true)
  try JSONEncoder().encode(values).write(to:file,options:.atomic)
  try FileManager.default.setAttributes([.posixPermissions:0o600],ofItemAtPath:file.path)
  peers=values
 }
 @discardableResult func add(_ invitation:PeerInvitation) throws -> UUID {
  let value=try invitation.validated()
  if let peer=peers.first(where:{$0.invitation.endpoint==value.endpoint}) {
   guard peer.invitation==value else {throw PeerError.message("This endpoint is already saved with different details. Verify the change with its operator, then remove the old entry before importing its replacement.")};return peer.id
  }
  let peer=SavedPeer(invitation:value);try persist(peers+[peer]);return peer.id
 }
 func credentials(_ id:UUID,ca:String,identity:String) throws {
  var values=peers;guard let index=values.firstIndex(where:{$0.id==id}) else{return}
  values[index].caPath=ca;values[index].identityPath=identity;try persist(values);checks[id]=nil
 }
 func remove(_ id:UUID) throws {try persist(peers.filter{$0.id != id});checks[id]=nil}
 func check(_ id:UUID,password:String) async {
  guard !checking.contains(id),let peer=peers.first(where:{$0.id==id}) else{return}
  checking.insert(id);defer{checking.remove(id)}
  do {let probe=try PeerProbe(peer:peer,password:password);let result=try await probe.run();if peers.contains(where:{$0.id==id}){checks[id]=result}}
  catch {if peers.contains(where:{$0.id==id}){checks[id]=PeerCheck(available:false,detail:error.localizedDescription)}}
 }
}
