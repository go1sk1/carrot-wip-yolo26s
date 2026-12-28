package kr.carrot.v5viewer;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import com.jcraft.jsch.*;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.util.*;
import java.util.zip.Inflater;

/** Read-only, single-blob, depth-one Git transport. Never checks out or executes repository files. */
final class PrivateGit {
    static final String REPO="go1sk1/CarrotV5-Models";
    static final String HOST="ssh.github.com";
    // GitHub's published ECDSA host key, including when SSH is carried on port 443.
    static final String PIN="ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTYAAAAIbmlzdHAyNTYAAABBBEmKSENjQEezOmxkZMy7opKgwFB9nkt5YRrYMjNuG5N87uRgg6CLrbo5wAdT/y6v0mKV0U2w0WZ2YB/++Tpockg=";
    static final int LIMIT=(8<<20)+4096;

    static byte[] bytes(String s){return s.getBytes(StandardCharsets.UTF_8);}
    static String str(byte[] b){return new String(b,StandardCharsets.UTF_8);}
    static String hex(byte[] b){
        StringBuilder s=new StringBuilder();
        for(byte v:b)s.append(Character.forDigit((v>>4)&15,16)).append(Character.forDigit(v&15,16));
        return s.toString();
    }
    static final class Internet implements SocketFactory {
        private final Network network;
        Internet(Context app)throws IOException{
            ConnectivityManager cm=(ConnectivityManager)app.getSystemService(Context.CONNECTIVITY_SERVICE);
            Network best=null;
            for(Network n:cm.getAllNetworks()){
                NetworkCapabilities cap=cm.getNetworkCapabilities(n);
                if(cap!=null&&cap.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
                    &&cap.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)){
                    best=n;if(n.equals(cm.getActiveNetwork()))break;
                }
            }
            if(best==null)throw new IOException("No internet");
            network=best;
        }
        public Socket createSocket(String host,int port)throws IOException{
            if(!HOST.equals(host)||port!=443)throw new IOException();
            Socket s=network.getSocketFactory().createSocket();
            try{s.connect(new InetSocketAddress(network.getByName(host),port),9000);s.setSoTimeout(18000);return s;}
            catch(IOException e){s.close();throw e;}
        }
        public InputStream getInputStream(Socket s)throws IOException{return s.getInputStream();}
        public OutputStream getOutputStream(Socket s)throws IOException{return s.getOutputStream();}
    }

    static final class Download {
        final String rev;
        final byte[] data;
        final SortedMap<String,String> tags;
        Download(String rev,byte[] data,SortedMap<String,String> tags){this.rev=rev;this.data=data;this.tags=tags;}
    }

    static Download get(Context app,String reader,String tag,String unchanged)throws Exception{
        JSch git=new JSch();
        git.setKnownHosts(new ByteArrayInputStream(bytes("["+HOST+"]:443 "+PIN+"\n")));
        byte[] secret=bytes(reader);
        try{git.addIdentity("models",secret,null,null);}finally{Arrays.fill(secret,(byte)0);}
        Session session=git.getSession("git",HOST,443);
        try{
            if(app!=null)session.setSocketFactory(new Internet(app));
            session.setConfig("StrictHostKeyChecking","yes");
            session.setConfig("PreferredAuthentications","publickey");
            session.setConfig("server_host_key","ecdsa-sha2-nistp256");
            session.setConfig("kex","ecdh-sha2-nistp256");
            session.setConfig("cipher.c2s","aes128-ctr");
            session.setConfig("cipher.s2c","aes128-ctr");
            session.setConfig("mac.c2s","hmac-sha2-256");
            session.setConfig("mac.s2c","hmac-sha2-256");
            session.setTimeout(20000);session.connect(13000);
            ChannelExec ch=(ChannelExec)session.openChannel("exec");
            try{
                ch.setCommand("git-upload-pack '"+REPO+".git'");
                ch.setPty(false);
                DataInputStream in=new DataInputStream(ch.getInputStream());
                OutputStream out=ch.getOutputStream();ch.connect(13000);
                return fetch(in,out,tag,unchanged);
            }finally{ch.disconnect();}
        }finally{session.disconnect();git.removeAllIdentity();}
    }
    static String line(DataInputStream in)throws IOException{
        byte[] n=new byte[4];in.readFully(n);
        int size=Integer.parseInt(str(n),16);
        if(size==0)return null;
        if(size<4||size>4096)throw new IOException();
        byte[] b=new byte[size-4];in.readFully(b);return str(b).trim();
    }
    static void send(OutputStream out,String text)throws IOException{
        out.write(bytes(String.format(Locale.US,"%04x",text.length()+4)+text));
    }
    static Download fetch(DataInputStream in,OutputStream out,String tag,String unchanged)throws Exception{
        SortedMap<String,String> tags=new TreeMap<>(Collections.reverseOrder());
        String head=null;
        for(int i=0;;i++){
            String l=line(in);
            if(l==null)break;
            if(i>4096||l.length()<42||!l.substring(0,40).matches("[0-9a-f]{40}"))throw new IOException("ref");
            int end=l.indexOf(0);String name=l.substring(41,end<0?l.length():end),sha=l.substring(0,40);
            if(name.equals("refs/heads/main"))head=sha;
            if(name.matches("refs/tags/v5/[0-9]{13}-[0-9a-f]{64}"))tags.put(name.substring(13),sha);
        }
        String rev=tag==null?head:tags.get(tag);
        if(rev==null)throw new IOException("unknown revision");
        if(rev.equals(unchanged)){
            out.write(bytes("0000"));out.flush();
            return new Download(rev,null,tags);
        }
        send(out,"want "+rev+" no-progress\n");send(out,"deepen 1\n");out.write(bytes("0000"));out.flush();
        for(int i=0;;i++){
            String l=line(in);
            if(l==null)break;
            if(i>3||!l.matches("shallow [0-9a-f]{40}"))throw new IOException("shallow");
        }
        send(out,"done\n");out.flush();
        if(!"NAK".equals(line(in)))throw new IOException("pack");
        byte[] pack=Report.read(in,LIMIT+(128<<10));
        return new Download(rev,unpack(pack,rev),tags);
    }
    static byte[] unpack(byte[] b,String revision)throws Exception{
        // A depth-one commit contains precisely commit, tree and blob. Reject
        // deltas, additional paths, malformed lengths and unbounded inflation.
        DataInputStream in=new DataInputStream(new ByteArrayInputStream(b));
        if(in.readInt()!=0x5041434b||in.readInt()!=2||in.readInt()!=3)throw new IOException("pack header");
        byte[][] raw=new byte[4][],ids=new byte[4][];
        for(int i=0;i<3;i++){
            int v=in.readUnsignedByte(),kind=(v>>4)&7,len=v&15;
            if(kind<1||kind>3||raw[kind]!=null)throw new IOException("object");
            for(int shift=4;(v&128)!=0;shift+=7){
                if(shift>18)throw new IOException("length");
                v=in.readUnsignedByte();len|=(v&127)<<shift;
            }
            if(len<=0||len>(kind==3?LIMIT:32768))throw new IOException("size");
            byte[] data=new byte[len];Inflater z=new Inflater();
            try{
                z.setInput(b,b.length-in.available(),in.available());
                int written=0;
                while(!z.finished()){
                    int count=z.inflate(data,written,len-written);
                    if(count==0)throw new IOException("truncated");
                    written+=count;
                }
                int used=(int)z.getBytesRead();
                if(written!=len||in.skipBytes(used)!=used)throw new IOException("length");
            }finally{z.end();}
            String type=kind==1?"commit":kind==2?"tree":"blob";
            MessageDigest hash=MessageDigest.getInstance("SHA-1");
            hash.update(bytes(type+" "+len+"\0"));ids[kind]=hash.digest(data);raw[kind]=data;
        }
        if(in.available()!=20||!revision.equals(hex(ids[1]))||
           !str(raw[1]).startsWith("tree "+hex(ids[2])+"\n"))throw new IOException("revision");
        ByteArrayOutputStream tree=new ByteArrayOutputStream();
        tree.write(bytes("100644 packet.v5\0"));tree.write(ids[3]);
        MessageDigest checksum=MessageDigest.getInstance("SHA-1");checksum.update(b,0,b.length-20);
        if(!Arrays.equals(raw[2],tree.toByteArray())||
           !MessageDigest.isEqual(checksum.digest(),Arrays.copyOfRange(b,b.length-20,b.length)))throw new IOException("tree");
        return raw[3];
    }
}
