package kr.carrot.v5viewer;

import android.content.Context;
import android.security.keystore.*;
import android.util.AtomicFile;
import java.io.*;
import java.security.*;
import java.security.spec.*;
import java.util.*;
import javax.crypto.Cipher;
import javax.crypto.spec.*;
import org.json.*;

/** Android Keystore binding, encrypted private-repository cache and one-call owner proof. */
final class ModelCloud {
    private static final String ALIAS="carrot-v5-phone-v1";
    private final File dir,recovery;
    private static final Object SYNC=new Object();
    ModelCloud(Context context){
        dir=context.getNoBackupFilesDir();
        recovery=new File(context.getFilesDir(),"v5-reader.enc");
    }
    File file(String name){return new File(dir,"model-"+name);}
    boolean hasReader(){
        File primary=file("binding");
        return primary.isFile()||recovery.isFile()||new File(primary+".bak").isFile()||new File(recovery+".bak").isFile();
    }
    static String hash(byte[] data)throws Exception{
        return PrivateGit.hex(MessageDigest.getInstance("SHA-256").digest(data));
    }
    static String b64(byte[] b){return Base64.getEncoder().encodeToString(b);}
    static byte[] bin(String s){return Base64.getDecoder().decode(s);}
    private static synchronized KeyStore store(boolean enrolling)throws Exception{
        KeyStore ks=KeyStore.getInstance("AndroidKeyStore");ks.load(null);
        if(enrolling&&!ks.containsAlias(ALIAS)){
            KeyPairGenerator k=KeyPairGenerator.getInstance("RSA","AndroidKeyStore");
            k.initialize(new KeyGenParameterSpec.Builder(ALIAS,KeyProperties.PURPOSE_DECRYPT|KeyProperties.PURPOSE_SIGN)
                .setKeySize(2048).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_RSA_OAEP)
                .setSignaturePaddings(KeyProperties.SIGNATURE_PADDING_RSA_PKCS1)
                .setDigests(KeyProperties.DIGEST_SHA256,KeyProperties.DIGEST_SHA1).build());
            k.generateKeyPair();
        }
        return ks;
    }
    // Only an explicit enrollment may create a key. A read or update must never replace it.
    String key()throws Exception{return b64(store(true).getCertificate(ALIAS).getPublicKey().getEncoded());}
    String id()throws Exception{
        java.security.cert.Certificate cert=store(false).getCertificate(ALIAS);
        return cert==null?"":hash(cert.getPublicKey().getEncoded());
    }
    boolean paired(String binding)throws Exception{
        // The Comma authenticates the phone's signature. The encrypted GitHub
        // reader is independent and may be missing after an interrupted enrollment.
        if(!binding.matches("[0-9a-f]{64}")||!binding.equals(id()))return false;
        if(secret()==null)throw new KeyStoreException("Phone signing key unavailable");
        return true;
    }
    private PrivateKey secret()throws Exception{return (PrivateKey)store(false).getKey(ALIAS,null);}
    private static synchronized void write(File file,byte[] body)throws Exception{
        AtomicFile atomic=new AtomicFile(file);FileOutputStream out=atomic.startWrite();
        try{out.write(body);atomic.finishWrite(out);}catch(Exception e){atomic.failWrite(out);throw e;}
    }
    private static synchronized byte[] read(File file,int limit)throws Exception{
        return Report.read(new AtomicFile(file).openRead(),limit);
    }
    private JSONObject unwrap(JSONObject envelope)throws Exception{
        String fp=id();
        if(!fp.equals(envelope.getString("binding")))throw new SecurityException();
        Cipher rsa=Cipher.getInstance("RSA/ECB/OAEPWithSHA-256AndMGF1Padding");
        rsa.init(Cipher.DECRYPT_MODE,secret(),new OAEPParameterSpec("SHA-256","MGF1",MGF1ParameterSpec.SHA1,PSource.PSpecified.DEFAULT));
        byte[] aes=rsa.doFinal(bin(envelope.getString("wrapped")));
        byte[] sealed=bin(envelope.getString("sealed"));
        Cipher c=Cipher.getInstance("AES/GCM/NoPadding");
        c.init(Cipher.DECRYPT_MODE,new SecretKeySpec(aes,"AES"),new GCMParameterSpec(128,sealed,0,12));
        Arrays.fill(aes,(byte)0);
        c.updateAAD(PrivateGit.bytes(fp));
        JSONObject data=new JSONObject(PrivateGit.str(c.doFinal(sealed,12,sealed.length-12)));
        if(!PrivateGit.REPO.equals(data.getString("repo")))throw new SecurityException();
        return data;
    }
    private JSONObject reader(JSONObject envelope)throws Exception{
        JSONObject cfg=unwrap(envelope);
        if(!cfg.getString("reader").startsWith("-----BEGIN RSA PRIVATE KEY-----"))throw new SecurityException();
        pin(cfg);
        return cfg;
    }
    void register(JSONObject envelope)throws Exception{
        synchronized(SYNC){
            reader(envelope);
            byte[] data=PrivateGit.bytes(envelope.toString());
            synchronized(ModelCloud.class){
                write(file("binding"),data);
                new AtomicFile(recovery).delete();
                try{write(recovery,data);}catch(IOException ignored){} // primary already committed
            }
            file("index").delete();file("latest").delete();file("selection").delete();
        }
    }
    private JSONObject config()throws Exception{
        // Migrate legacy installs lazily. Both copies are sealed to this Keystore
        // key. Never restore unverified bytes or export the private key.
        synchronized(ModelCloud.class){
            File primary=file("binding");
            byte[] data;
            JSONObject cfg;
            try{
                data=read(primary,12288);
                cfg=reader(new JSONObject(PrivateGit.str(data)));
            }catch(Exception unavailable){
                data=read(recovery,12288);
                cfg=reader(new JSONObject(PrivateGit.str(data)));
                try{write(primary,data);}catch(IOException ignored){}
                return cfg;
            }
            try{
                if(!recovery.isFile()||!Arrays.equals(data,read(recovery,12288)))write(recovery,data);
            }catch(IOException ignored){}
            return cfg;
        }
    }
    private PublicKey pin(JSONObject cfg)throws Exception{
        return KeyFactory.getInstance("EC").generatePublic(new X509EncodedKeySpec(bin(cfg.getString("verify"))));
    }
    private JSONObject verify(byte[] packet,PublicKey pc)throws Exception{
        int h=-1,d=-1;
        for(int i=0;i<Math.min(2300,packet.length);i++){
            if(packet[i]==10){if(h<0)h=i;else{d=i;break;}}
        }
        if(h<1||h>160||d<=h+1||d-h>2049)throw new SecurityException("header");
        Signature sig=Signature.getInstance("SHA256withECDSA");
        sig.initVerify(pc);sig.update(PrivateGit.bytes("carrot-private-model-v1\n"));
        sig.update(packet,h+1,packet.length-h-1);
        if(!sig.verify(bin(PrivateGit.str(Arrays.copyOf(packet,h)))))throw new SecurityException("seal");
        JSONObject row=new JSONObject(PrivateGit.str(Arrays.copyOfRange(packet,h+1,d)));
        if(row.getInt("format")!=5||!row.getString("id").matches("[0-9a-f]{64}")||
            row.getInt("bytes")!=packet.length-d-1-28)throw new SecurityException("format");
        return row;
    }
    JSONObject index(){
        try{return new JSONObject(PrivateGit.str(read(file("index"),524288)));}
        catch(Exception absent){return new JSONObject();}
    }
    private JSONObject downloadInfo(JSONObject cfg,String name,byte[] packet,String rev)throws Exception{
        JSONObject info=verify(packet,pin(cfg));
        info.put("commit",rev).put("cache",name);
        return info;
    }
    JSONObject fetch(Context app,String tag)throws Exception{
        synchronized(SYNC){
            JSONObject cfg=config(),idx=index();
            String prev=idx.optString("head");
            if(tag==null){
                try{if(!prev.equals(cached("latest").getString("commit")))prev="";}catch(Exception e){prev="";}
            }
            PrivateGit.Download result=PrivateGit.get(app,cfg.getString("reader"),tag,tag==null?prev:"");
            String slot=tag==null?"latest":"selection";
            JSONObject info;
            if(result.data!=null){
                info=downloadInfo(cfg,slot,result.data,result.rev);
                if(tag!=null&&!tag.endsWith("-"+info.getString("id")))throw new SecurityException("tag");
                write(file(slot),result.data);
                idx.put(slot,new JSONObject().put("commit",result.rev).put("sha",hash(result.data)));
            }else info=cached(slot);
            if(tag==null)idx.put("head",result.rev);
            JSONArray refs=new JSONArray();
            for(String t:result.tags.keySet()){
                if(refs.length()==1024)break;
                refs.put(new JSONObject().put("tag",t).put("commit",result.tags.get(t)));
            }
            idx.put("refs",refs);
            write(file("index"),PrivateGit.bytes(idx.toString()));
            return info;
        }
    }
    JSONObject cached(String name)throws Exception{
        if(!name.equals("latest")&&!name.equals("selection"))throw new SecurityException();
        JSONObject rec=index().getJSONObject(name);
        byte[] data=read(file(name),PrivateGit.LIMIT);
        if(!hash(data).equals(rec.getString("sha")))throw new SecurityException();
        return downloadInfo(config(),name,data,rec.getString("commit"));
    }
    void clearSelection(String id,String commit)throws Exception{
        // The only removable download is the single, explicit version selection.
        // Revalidate under the same lock as fetch and registration.
        synchronized(SYNC){
            JSONObject saved=cached("selection");
            if(!id.equals(saved.getString("id"))||!commit.equals(saved.getString("commit")))throw new SecurityException();
            JSONObject idx=index();
            idx.getJSONObject("selection");
            File current=file("selection");
            new AtomicFile(current).delete();
            if(current.exists()||new File(current+".bak").exists()||new File(current+".new").exists())throw new IOException();
            idx.remove("selection");
            write(file("index"),PrivateGit.bytes(idx.toString()));
        }
    }
    String commit(String digest){
        JSONArray refs=index().optJSONArray("refs");
        if(refs!=null)for(int n=0;n<refs.length();n++){
            JSONObject ref=refs.optJSONObject(n);
            if(ref!=null&&ref.optString("tag").endsWith("-"+digest))return ref.optString("commit");
        }
        return "";
    }
    JSONObject signedRemoval(String ticket,String revision,String target)throws Exception{
        if(!ticket.matches("[0-9a-f]{32}")||!revision.matches("[0-9a-f]{64}")||!target.matches("[0-9a-f]{64}"))
            throw new SecurityException();
        Signature sig=Signature.getInstance("SHA256withRSA");
        sig.initSign(secret());
        sig.update(PrivateGit.bytes("carrot-delete-v1\n"+ticket+"\n"+revision+"\n"+target));
        return new JSONObject().put("action","delete_signed").put("ticket",ticket).put("signature",b64(sig.sign()));
    }
    JSONObject signed(String ticket,String revision,JSONObject choice)throws Exception{
        String target=choice.getString("id");
        byte[] packet=new byte[0];
        if(choice.has("cache")){
            String name=choice.getString("cache");
            if(!name.equals("latest")&&!name.equals("selection"))throw new SecurityException();
            packet=read(file(name),PrivateGit.LIMIT);
            JSONObject rec=index().getJSONObject(name);
            String commit=rec.getString("commit");
            if(!verify(packet,pin(config())).getString("id").equals(target)||!hash(packet).equals(rec.getString("sha"))||
                !commit.matches("[0-9a-f]{40}")||!commit.equals(choice.getString("commit")))throw new SecurityException();
            // The Git object id only exists after the PC has signed and published the model.
            // Bind it to the phone signature so the Comma can retain it with the report.
            byte[] archive=new byte[41+packet.length];
            System.arraycopy(PrivateGit.bytes(commit+"\n"),0,archive,0,41);
            System.arraycopy(packet,0,archive,41,packet.length);
            packet=archive;
        }
        String message="carrot-select-v1\n"+ticket+"\n"+revision+"\n"+target+"\n"+hash(packet);
        Signature sig=Signature.getInstance("SHA256withRSA");
        sig.initSign(secret());sig.update(PrivateGit.bytes(message));
        return new JSONObject().put("action","signed").put("ticket",ticket)
            .put("signature",b64(sig.sign())).put("packet",b64(packet));
    }
}
