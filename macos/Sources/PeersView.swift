import SwiftUI
import AppKit

struct PeersView:View {
 @ObservedObject var store:PeerStore
 @State private var selected:UUID?
 @State private var creating=false
 @State private var name=""
 @State private var endpoint=""
 @State private var model=""
 @State private var worker="0"
 @State private var fingerprint=""
 @State private var repository=""
 @State private var revision=""
 @State private var ca=""
 @State private var identity=""
 @State private var password=""
 @State private var message=""
 @State private var error=""
 var selectedPeer:SavedPeer? {store.peers.first{$0.id==selected}}
 var body:some View {
  VStack(alignment:.leading,spacing:18) {
   Text("Exchange invitations with trusted worker operators. Importing saves public details only; checks run when you request them.").foregroundStyle(.secondary)
   Panel(title:"Peer invitations") {
    HStack {Button("Import invitation…"){importInvitation()};Button("Create invitation…"){creating=true};Spacer();Text("\(store.peers.count) saved").font(.caption).foregroundStyle(.secondary)}
    if store.peers.isEmpty {Text("No peers saved. Import a .rogue-peer.json invitation or create one from your worker service details.").font(.callout).foregroundStyle(.secondary)}
    ForEach(store.peers) {peer in
     Button {selected=peer.id} label: {
      HStack(alignment:.top) {
       Circle().fill(store.checking.contains(peer.id) ? Color.orange:store.checks[peer.id] == nil ? Color.gray:store.checks[peer.id]!.available ? Color.green:Color.red).frame(width:8,height:8).padding(.top,5)
       VStack(alignment:.leading,spacing:4) {Text(peer.invitation.name).fontWeight(.semibold);Text("Worker \(peer.invitation.worker) · \(peer.invitation.endpoint)").font(.caption).textSelection(.enabled)
        if let check=store.checks[peer.id] {Text(check.detail).font(.caption).foregroundStyle(.secondary);Text("Last checked \(check.checkedAt.formatted(date:.abbreviated,time:.standard)) · not a live guarantee").font(.caption2).foregroundStyle(.secondary)}
        else {Text("Not checked this session").font(.caption).foregroundStyle(.secondary)}
       };Spacer();if store.checking.contains(peer.id){ProgressView().controlSize(.small)}
      }.padding(10).frame(maxWidth:.infinity,alignment:.leading).background(selected==peer.id ? Color.blue.opacity(0.10):Color.primary.opacity(0.025),in:RoundedRectangle(cornerRadius:6))
     }.buttonStyle(.plain)
    }
   }
   if let peer=selectedPeer {
    Panel(title:"Selected worker") {
     Text(peer.invitation.name).font(.headline)
     Text("Model · \(peer.invitation.modelVersion)").font(.system(size:11,design:.monospaced)).textSelection(.enabled)
     Text("Certificate SHA-256 · \(peer.invitation.certificateSHA256)").font(.system(size:11,design:.monospaced)).textSelection(.enabled)
     if !peer.invitation.repository.isEmpty {Text("Weights · \(peer.invitation.repository)\nRevision · \(peer.invitation.revision)").font(.caption).textSelection(.enabled)}
     Text("Local authentication files").font(.subheadline).fontWeight(.semibold)
     HStack{Field(name:"Trusted CA (PEM / DER)",value:$ca);Button("Choose…"){chooseFile{$0.map{ca=$0.path}}}}
     HStack{Field(name:"Client identity (.p12)",value:$identity);Button("Choose…"){chooseFile{$0.map{identity=$0.path}}}}
     HStack {Text("Identity password").foregroundStyle(.secondary).frame(width:170,alignment:.leading);SecureField("Not saved; cleared after each check",text:$password).textFieldStyle(.roundedBorder)}
     Text("The operator must authorize your client certificate. Verify the invitation fingerprint through a trusted channel. Private keys and passwords are never included in exported invitations.").font(.caption).foregroundStyle(.secondary)
     HStack {
      Button("Save local paths"){perform{try store.credentials(peer.id,ca:ca,identity:identity);message="Local credential paths saved."}}
      Button("Check availability"){
       perform{try store.credentials(peer.id,ca:ca,identity:identity);let secret=password;password="";Task{await store.check(peer.id,password:secret)}}
      }.buttonStyle(MonochromeActionStyle()).disabled(ca.isEmpty || identity.isEmpty || store.checking.contains(peer.id))
      Button("Export invitation…"){exportInvitation(peer.invitation)}
      Spacer();Button("Remove…"){remove(peer)}.disabled(store.checking.contains(peer.id))
     }
    }
   }
   if !message.isEmpty {Text(message).font(.caption).foregroundStyle(.secondary)}
   Text("Peers are a discovery and diagnostic tool. They do not yet route Chat or Completions to remote workers. Those workflows still use ARC jobs. A reachable TLS endpoint or private network is required; invitations do not bypass firewalls.").font(.caption).foregroundStyle(.secondary)
  }.onChange(of:selected){_,_ in ca=selectedPeer?.caPath ?? "";identity=selectedPeer?.identityPath ?? "";password="";message=""}
   .onAppear{if !store.error.isEmpty{error=store.error}}
   .alert("ROGUE peers",isPresented:Binding(get:{!error.isEmpty},set:{if !$0{error=""}})){Button("OK"){error=""}}message:{Text(error)}
   .sheet(isPresented:$creating){invitationSheet}
 }
 var invitationSheet:some View {
  VStack(alignment:.leading,spacing:14) {
   Text("Create worker invitation").font(.title2)
   Text("Describe an already running worker. This does not launch a service or publish your endpoint.").foregroundStyle(.secondary)
   Field(name:"Name",value:$name);Field(name:"HTTPS origin",value:$endpoint);Field(name:"Worker ID",value:$worker)
   Field(name:"Model version SHA-256",value:$model)
   HStack{Field(name:"Server certificate SHA-256",value:$fingerprint);Button("Read certificate…"){chooseFile{url in if let url{perform{fingerprint=peerFingerprint(try peerCertificate(Data(contentsOf:url)))}}}}}
   Field(name:"HF repository (optional)",value:$repository);Field(name:"HF commit revision",value:$revision)
   Text("Use the exact manifest version and leaf certificate of the worker service. Certificate renewal requires a new invitation. No credential files are exported.").font(.caption).foregroundStyle(.secondary)
   if !error.isEmpty{Text(error).foregroundStyle(.red).font(.caption)}
   HStack{Button("Cancel"){creating=false;error=""};Spacer();Button("Save peer"){
    perform{guard let id=Int(worker) else{throw PeerError.message("Enter a numeric worker ID.")}
     let invitation=PeerInvitation(name:name,endpoint:endpoint,modelVersion:model,worker:id,certificateSHA256:fingerprint,repository:repository,revision:revision)
     selected=try store.add(invitation);creating=false;message="Peer saved. Export its invitation to share it."}
   }.buttonStyle(MonochromeActionStyle())}
  }.padding(24).frame(width:800)
 }
 func perform(_ action:()throws->Void){do{try action()}catch{self.error=error.localizedDescription}}
 func chooseFile(_ completion:(URL?)->Void){let p=NSOpenPanel();p.canChooseDirectories=false;p.allowsMultipleSelection=false;completion(p.runModal() == .OK ? p.url:nil)}
 func importInvitation(){chooseFile{url in if let url{perform{let handle=try FileHandle(forReadingFrom:url);defer{try? handle.close()};let data=try handle.read(upToCount:16385) ?? Data();selected=try store.add(PeerInvitation.decode(data));message="Invitation saved; no connection has been made."}}}}
 func exportInvitation(_ invitation:PeerInvitation){let p=NSSavePanel();p.nameFieldStringValue="worker-\(invitation.worker).rogue-peer.json";if p.runModal() == .OK,let url=p.url{perform{try invitation.encoded().write(to:url,options:.atomic);message="Public invitation exported."}}}
 func remove(_ peer:SavedPeer){let a=NSAlert();a.messageText="Remove \(peer.invitation.name)?";a.informativeText="This removes the saved entry. It does not stop the worker or delete credentials.";a.addButton(withTitle:"Remove");a.addButton(withTitle:"Keep");if a.runModal() == .alertFirstButtonReturn{perform{try store.remove(peer.id);selected=nil}}}
}
