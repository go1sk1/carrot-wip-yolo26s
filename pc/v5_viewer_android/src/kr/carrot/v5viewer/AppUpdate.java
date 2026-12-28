package kr.carrot.v5viewer;

import android.app.*;
import android.content.*;
import android.content.pm.*;
import android.net.*;
import android.os.*;
import android.provider.Settings;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import javax.net.ssl.HttpsURLConnection;
import org.json.*;

/** Explicit checks only. The APK must belong to this app and the existing release signer. */
final class AppUpdate {
    static final String REPO="go1sk1/carrot-wip-yolo26s";
    static final String FEED="https://raw.githubusercontent.com/"+REPO+"/carrot-v5-viewer-updates/version.json";
    static final String PACKAGE="kr.carrot.v5viewer";
    static final String CERT="c4d51c757562a088b90ae2626bf3d2cb62e2ffa92b92c84a6e55a973dad784dc";
    static final int LIMIT=32*1024*1024;
    private final Activity owner;
    private AlertDialog dialog;
    private Release waiting;
    private volatile int generation;
    AppUpdate(Activity owner){this.owner=owner;}
    static String installed(Context context){
        try{return context.getPackageManager().getPackageInfo(PACKAGE,0).versionName;}
        catch(Exception e){return "—";}
    }
    static long code(PackageInfo info){return Build.VERSION.SDK_INT>=28?info.getLongVersionCode():info.versionCode;}
    static int flags(){return Build.VERSION.SDK_INT>=28?PackageManager.GET_SIGNING_CERTIFICATES:PackageManager.GET_SIGNATURES;}
    static String signer(PackageInfo info)throws Exception{
        Signature[] signatures=Build.VERSION.SDK_INT>=28?info.signingInfo.getApkContentsSigners():info.signatures;
        if(signatures==null||signatures.length!=1)throw new SecurityException();
        return Report.sha(signatures[0].toByteArray());
    }

    static final class Release {
        final String name,url,sha;
        final int code,size;
        Release(JSONObject data)throws Exception{
            JSONObject file=data.getJSONObject("apk");
            name=data.getString("version");code=data.getInt("version_code");size=file.getInt("bytes");
            sha=file.getString("sha256");url=file.getString("url");
            if(data.getInt("schema")!=1||!PACKAGE.equals(data.getString("package"))||code<1||size<1024||size>LIMIT||
                !name.matches("[0-9]{1,5}\\.[0-9]{1,5}\\.[0-9]{1,5}")||!sha.matches("[0-9a-f]{64}")||
                !CERT.equals(file.getString("signer_sha256"))||
                !url.equals("https://github.com/"+REPO+"/releases/download/carrot-v5-viewer-v"+name+"/CarrotV5Viewer-"+name+".apk"))
                throw new SecurityException();
        }
    }
    static boolean allowed(URL u){
        return "https".equals(u.getProtocol())&&u.getUserInfo()==null&&(u.getPort()==-1||u.getPort()==443)
            &&Arrays.asList("raw.githubusercontent.com","github.com","release-assets.githubusercontent.com",
                "objects.githubusercontent.com","github-releases.githubusercontent.com").contains(u.getHost());
    }
    static byte[] fetch(Context app,String address,int limit)throws Exception{
        ConnectivityManager cm=(ConnectivityManager)app.getSystemService(Context.CONNECTIVITY_SERVICE);
        // The process may be bound to a Comma hotspot without Internet.
        Network net=cm.getActiveNetwork();
        for(Network n:cm.getAllNetworks()){
            NetworkCapabilities cap=cm.getNetworkCapabilities(n);
            if(cap!=null&&cap.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
                &&cap.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)){
                net=n;if(n.equals(cm.getActiveNetwork()))break;
            }
        }
        URL url=new URL(address);
        for(int hop=0;hop<5;hop++){
            if(!allowed(url))throw new SecurityException();
            HttpsURLConnection c=(HttpsURLConnection)(net==null?url.openConnection():net.openConnection(url));
            try{
                c.setConnectTimeout(10000);c.setReadTimeout(35000);c.setInstanceFollowRedirects(false);
                c.setUseCaches(false);c.setRequestProperty("Cache-Control","no-cache");
                c.setRequestProperty("User-Agent","CarrotV5Viewer/"+installed(app));
                int rc=c.getResponseCode();
                if(rc==301||rc==302||rc==303||rc==307||rc==308){
                    String next=c.getHeaderField("Location");if(next==null)throw new IOException();
                    url=new URL(url,next);continue;
                }
                if(rc!=200||c.getContentLengthLong()>limit)throw new IOException();
                return Report.read(c.getInputStream(),limit);
            }finally{c.disconnect();}
        }
        throw new IOException();
    }
    static Release latest(Context context)throws Exception{
        byte[] bytes=fetch(context,FEED,65536);
        return new Release(new JSONObject(new String(bytes,StandardCharsets.UTF_8)));
    }
    static void validate(Context context,Release release,File file,long current)throws Exception{
        if(release.code<=current||file.length()!=release.size||
            !release.sha.equals(Report.sha(Report.read(new FileInputStream(file),release.size))))throw new SecurityException();
        PackageManager pm=context.getPackageManager();
        PackageInfo candidate=pm.getPackageArchiveInfo(file.getAbsolutePath(),flags());
        if(candidate==null||!PACKAGE.equals(candidate.packageName)||release.code!=code(candidate)||
            !release.name.equals(candidate.versionName)||!CERT.equals(signer(candidate))||
            !CERT.equals(signer(pm.getPackageInfo(PACKAGE,flags()))))throw new SecurityException();
    }
    private long current()throws Exception{return code(owner.getPackageManager().getPackageInfo(PACKAGE,0));}
    private boolean live(int seq){return generation==seq&&!owner.isDestroyed()&&!owner.isFinishing();}
    private void show(String message,String action,Runnable onClick){
        if(dialog!=null)dialog.dismiss();
        AlertDialog.Builder builder=new AlertDialog.Builder(owner).setTitle("앱 업데이트").setMessage(message)
            .setNegativeButton(action==null?"닫기":"취소",(d,w)->generation++)
            .setOnCancelListener(d->generation++);
        if(action!=null)builder.setPositiveButton(action,(d,w)->onClick.run());
        dialog=builder.show();
    }
    void close(){generation++;waiting=null;if(dialog!=null)dialog.dismiss();}
    void check(){
        int seq=++generation;
        show("GitHub에서 CARROT 조향보조의 새 버전을 확인하고 있습니다…",null,null);
        new Thread(()->{
            try{
                Release r=latest(owner);long now=current();
                owner.runOnUiThread(()->{
                    if(!live(seq))return;
                    if(r.code<=now)show("현재 v"+installed(owner)+"  ·  설치할 새 버전이 없습니다.",null,null);
                    else show("현재 v"+installed(owner)+"  →  새 버전 v"+r.name+
                        "\n\nGitHub에서 APK를 받아 파일과 서명을 확인합니다. 학습 결과는 변경되지 않습니다.",
                        "다운로드",()->download(r));
                });
            }catch(Exception e){failure(seq,e);}
        },"v5-check").start();
    }
    private void failure(int seq,Exception e){
        owner.runOnUiThread(()->{
            if(!live(seq))return;
            show(e instanceof SecurityException||e instanceof JSONException?
                "버전, 파일 또는 서명이 일치하지 않아 설치를 중단했습니다.":
                "GitHub에서 업데이트를 확인하지 못했습니다. 인터넷 연결을 확인하세요.","다시 확인",this::check);
        });
    }
    private void download(Release r){
        int seq=++generation;
        show("v"+r.name+" 다운로드 및 서명 확인 중…",null,null);
        new Thread(()->{
            File tmp=null;
            try{
                byte[] bytes=fetch(owner,r.url,r.size);
                if(bytes.length!=r.size||!r.sha.equals(Report.sha(bytes)))throw new SecurityException();
                tmp=File.createTempFile("v5-",".apk",owner.getCacheDir());
                try(FileOutputStream out=new FileOutputStream(tmp)){out.write(bytes);out.getFD().sync();}
                validate(owner,r,tmp,current());
                if(seq!=generation)return;
                Files.move(tmp.toPath(),UpdateProvider.file(owner).toPath(),StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING);
                owner.runOnUiThread(()->{if(live(seq))show("v"+r.name+"  ·  파일과 앱 서명이 일치합니다.\nAndroid 설치 화면에서 업데이트를 완료하세요.","설치",()->install(r));});
            }catch(Exception e){failure(seq,e);}
            finally{if(tmp!=null)tmp.delete();}
        },"v5-download").start();
    }
    private void install(Release r){
        try{
            if(!owner.getPackageManager().canRequestPackageInstalls()){
                show("Android에서 이 앱의 설치 허용을 켠 뒤 돌아오면 설치 화면이 열립니다.","설정 열기",()->{
                    try{
                        waiting=r;
                        owner.startActivity(new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,Uri.parse("package:"+PACKAGE)));
                    }catch(Exception e){waiting=null;show("Android 설정에서 앱 설치 권한을 확인하세요.",null,null);}
                });return;
            }
            validate(owner,r,UpdateProvider.file(owner),current());
            Intent intent=new Intent(Intent.ACTION_VIEW).setDataAndType(UpdateProvider.URI,UpdateProvider.TYPE)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            owner.startActivity(intent);
        }catch(Exception e){show("설치 파일 또는 Android 설치 권한을 확인하세요.",null,null);}
    }
    void resume(){
        if(waiting!=null){
            Release r=waiting;waiting=null;
            if(owner.getPackageManager().canRequestPackageInstalls())install(r);
            else show("설치 권한이 없어 업데이트를 중단했습니다.",null,null);
        }
    }
}
