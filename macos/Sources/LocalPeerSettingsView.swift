import SwiftUI
import AppKit

struct LocalPeerSettingsView:View {
 @EnvironmentObject var s:Workspace
 @ObservedObject var peers:PeerStore
 var body:some View {
  VStack(alignment:.leading,spacing:12) {
   HStack{Field(name:"Local Python executable",value:$s.localGeneration.python);Button("Choose…"){choose(directory:false){s.localGeneration.python=$0.path}}}
   HStack{Field(name:"Local model export",value:$s.localGeneration.model);Button("Choose…"){choose(directory:true){s.localGeneration.model=$0.path}}}
   HStack{Field(name:"CPU threads",value:$s.localGeneration.threads);Field(name:"Peer timeout (seconds)",value:$s.localGeneration.timeout)}
   BlueTabs(title:"Vector transport",selection:$s.localGeneration.transport,options:[("Binary FP32","binary"),("JSON comparison","json")])
   Text("Context, tokenizer, KV cache, CAA and decoding run on this Mac. Select workers below; they receive contextual vectors over TLS. Install ROGUE with its peers extra in the chosen Python environment. The model directory needs matching context/decoder weights, config and manifest; worker weights stay remote.").font(.caption).foregroundStyle(.secondary)
   if peers.peers.isEmpty{Button("Add saved peers…"){s.tab="Peers"}}
   ForEach(peers.peers){peer in
    VStack(alignment:.leading,spacing:6){
     Toggle("\(peer.invitation.name) · worker \(peer.invitation.worker)",isOn:Binding(get:{s.localGeneration.selected.contains(peer.id)},set:{enabled in s.localGeneration.selected.removeAll{$0==peer.id};if enabled{s.localGeneration.selected.append(peer.id)}}))
     if s.localGeneration.selected.contains(peer.id){Text(peer.invitation.endpoint).font(.caption).textSelection(.enabled);SecureField("Client identity password for this run (not saved)",text:Binding(get:{s.peerPasswords[peer.id] ?? ""},set:{s.peerPasswords[peer.id]=$0})).textFieldStyle(.roundedBorder)
      if peer.caPath.isEmpty || peer.identityPath.isEmpty{Text("Set this peer's local CA and identity paths in Connection → Peers.").font(.caption).foregroundStyle(.orange)}
     }
    }
   }
   HStack{Button("Save local settings"){s.saveLocalGeneration()};Button("Manage peers"){s.tab="Peers"};Button("Local setup guide"){NSWorkspace.shared.open(URL(string:"https://github.com/FL2744/ROGUE/blob/main/training/10-local-generation.md")!)}}
   Text("A successful health check is not required in advance: generation validates peers again. At least one selected worker must respond. TLS does not hide vectors from the worker operator. No fallback to ARC or unselected workers occurs.").font(.caption).foregroundStyle(.secondary)
  }.disabled(s.busy)
 }
 func choose(directory:Bool,_ action:(URL)->Void){let panel=NSOpenPanel();panel.canChooseDirectories=directory;panel.canChooseFiles = !directory;panel.allowsMultipleSelection=false;if panel.runModal() == .OK,let url=panel.url{action(url)}}
}
