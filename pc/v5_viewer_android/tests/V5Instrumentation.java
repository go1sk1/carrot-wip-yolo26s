package kr.carrot.v5viewer;

import android.app.*;
import android.content.*;
import android.os.*;
import android.view.accessibility.AccessibilityNodeInfo;
import android.webkit.WebView;
import java.io.*;
import java.lang.reflect.*;
import java.net.*;
import java.util.*;
import java.nio.file.Files;
import java.security.*;
import java.security.spec.*;
import javax.crypto.Cipher;
import javax.crypto.spec.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicReference;
import org.json.*;

/** Test emulator only. Every displayed road sample is explicitly synthetic. */
public final class V5Instrumentation extends Instrumentation {
    int checks;Activity activity;WebView web;StringBuilder report=new StringBuilder();
    private boolean verifyRelease;
    private String cloudTest,upgrade;
    private String latency;
    private String fixture="http://10.0.2.2:7000";
    @Override public void onCreate(Bundle args){
        super.onCreate(args);
        verifyRelease="yes".equals(args.getString("verifyRelease"));cloudTest=args.getString("cloud");latency=args.getString("latency");
        upgrade=args.getString("upgrade");
        if(latency!=null&&"yes".equals(args.getString("reverse")))fixture="http://10.0.2.16:7000";
        start();
    }
    void check(boolean value,String label){if(!value)throw new AssertionError(label);checks++;report.append("PASS ").append(label).append('\n');}
    AccessibilityNodeInfo find(String text,boolean edit){
        AccessibilityNodeInfo root=getUiAutomation().getRootInActiveWindow();if(root==null)return null;
        ArrayDeque<AccessibilityNodeInfo> nodes=new ArrayDeque<>();nodes.add(root);
        while(!nodes.isEmpty()){
            AccessibilityNodeInfo n=nodes.remove();
            if(n.isVisibleToUser()&&(edit?"android.widget.EditText".contentEquals(n.getClassName()):text.contentEquals(n.getText()==null?"":n.getText())))return n;
            for(int i=0;i<n.getChildCount();i++){AccessibilityNodeInfo child=n.getChild(i);if(child!=null)nodes.add(child);}
        }return null;
    }
    void click(String text)throws Exception{
        long deadline=SystemClock.uptimeMillis()+12000;
        while(SystemClock.uptimeMillis()<deadline){AccessibilityNodeInfo n=find(text,false);if(n!=null&&n.performAction(AccessibilityNodeInfo.ACTION_CLICK)){SystemClock.sleep(250);return;}SystemClock.sleep(100);}
        throw new AssertionError("button "+text);
    }
    void enterCode(String digits)throws Exception{enterCode(digits,"변경 확인");}
    void enterCode(String digits,String submit)throws Exception{
        long until=SystemClock.uptimeMillis()+7500;
        while(SystemClock.uptimeMillis()<until){
            AccessibilityNodeInfo input=find("",true);
            if(input!=null){
                Bundle b=new Bundle();b.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE,digits);
                if(input.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT,b)){click(submit);return;}
            }
            SystemClock.sleep(100);
        }
        throw new AssertionError("confirmation field");
    }
    void waitText(String name)throws Exception{
        long until=SystemClock.uptimeMillis()+8000;
        while(SystemClock.uptimeMillis()<until){
            if(find(name,false)!=null){check(true,name);return;}SystemClock.sleep(100);
        }
        throw new AssertionError("missing "+name);
    }
    void waitDetail(String name)throws Exception{
        // The expanded list extends below the fold at large display scales.
        long deadline=SystemClock.uptimeMillis()+800;
        while(SystemClock.uptimeMillis()<deadline&&find(name,false)==null)SystemClock.sleep(60);
        AccessibilityNodeInfo visible=find(name,false);
        android.graphics.Rect area=new android.graphics.Rect();
        if(visible!=null)visible.getBoundsInScreen(area);
        if(visible==null||(visible.isClickable()&&area.height()<44*getTargetContext().getResources().getDisplayMetrics().density)){
            AccessibilityNodeInfo root=getUiAutomation().getRootInActiveWindow();
            if(root!=null){
                ArrayDeque<AccessibilityNodeInfo> nodes=new ArrayDeque<>();nodes.add(root);
                while(!nodes.isEmpty()){
                    AccessibilityNodeInfo n=nodes.remove();
                    if(n.isScrollable()&&n.performAction(AccessibilityNodeInfo.ACTION_SCROLL_FORWARD))break;
                    for(int i=0;i<n.getChildCount();i++){
                        AccessibilityNodeInfo child=n.getChild(i);if(child!=null)nodes.add(child);
                    }
                }
            }
            SystemClock.sleep(430);
        }
        waitText(name);
    }
    void deletionTrial(boolean paired)throws Exception{
        waitText("현재 선택");
        waitDetail("삭제");
        android.graphics.Rect bounds=new android.graphics.Rect();
        find("삭제",false).getBoundsInScreen(bounds);
        float density=getTargetContext().getResources().getDisplayMetrics().density;
        check(bounds.width()>=70*density,"delete button has a usable width");
        screenshot("old-model-delete");
        click("삭제");waitText("콤마에서 이 모델을 삭제할까요?");screenshot("confirm-delete");
        click("취소");waitText("삭제");
        check(!request("/__fixture/power/status").getBoolean("removed"),"cancel keeps old model");
        if(paired){
            click("삭제");click("콤마에서 삭제");
        }else{
            click("삭제");click("확인 번호 요청");waitText("삭제 확인");screenshot("delete-code");
            enterCode("111111","삭제 확인");waitText("번호가 일치하지 않습니다. 새로고침하고 모델을 다시 선택하세요.");
            check(!request("/__fixture/power/status").getBoolean("removed"),"wrong code keeps old model");
            click("새로고침");waitText("현재 선택");waitDetail("삭제");
            click("삭제");click("확인 번호 요청");enterCode("012345","삭제 확인");
        }
        waitText("콤마에서 모델 aaaaaaaa을 삭제했습니다.");waitText("콤마에 보관된 버전  ·  1개");
        JSONObject status=request("/__fixture/power/status");
        check(status.getBoolean("removed")&&status.getString("current").startsWith("b")&&status.isNull("queued"),
            paired?"Keystore-authorized removal only":"code-authorized removal only");
        check(find("삭제",false)==null&&find("이 버전으로 롤백",false)==null,"remaining protected model has no delete or rollback");
        click("새로고침");waitText("콤마에 보관된 버전  ·  1개");screenshot("removed");
    }
    void enrollmentTrial()throws Exception{
        request("/__fixture/reset");
        request("/__fixture/enroll/drive");
        press("models");
        String pair="휴대폰 등록  ·  최초 1회 인증";
        click(pair);click("등록 시작");
        waitText("P단에 완전히 정차하고 주행보조를 끈 뒤 휴대폰 등록을 다시 시작하세요.");
        check(find("",true)==null,"no phone code field while driving");
        request("/__fixture/enroll/park");
        click("새로고침");click(pair);click("등록 시작");
        waitText("P단 유지 · 콤마 주행 화면에서 번호를 확인하세요");
        waitText("등록 확인");screenshot("park-registration");
        request("/__fixture/enroll/drive");
        enterCode("000042","등록 확인");
        waitText("등록이 취소됐거나 시간이 지났습니다. 주차 상태에서 휴대폰 등록을 다시 시작하세요.");
        request("/__fixture/enroll/offroad");
        click("새로고침");click(pair);click("등록 시작");
        waitText("시동을 끈 채 콤마 화면에서 번호를 확인하세요");
        enterCode("111111","등록 확인");
        waitText("번호가 일치하지 않습니다. 휴대폰 등록을 다시 시작하세요.");
        click("닫기");
    }
    void updateValidation()throws Exception{
        Context ctx=getTargetContext();
        Class<?> update=Class.forName("kr.carrot.v5viewer.AppUpdate"),release=Class.forName("kr.carrot.v5viewer.AppUpdate$Release");
        Constructor<?> create=release.getDeclaredConstructor(JSONObject.class);create.setAccessible(true);
        File apk=new File(ctx.getApplicationInfo().sourceDir);
        StringBuilder sha=new StringBuilder();
        for(byte b:java.security.MessageDigest.getInstance("SHA-256").digest(java.nio.file.Files.readAllBytes(apk.toPath())))sha.append(String.format("%02x",b&255));
        String name=ctx.getPackageManager().getPackageInfo(ctx.getPackageName(),0).versionName;
        long code=ctx.getPackageManager().getPackageInfo(ctx.getPackageName(),0).versionCode;
        JSONObject file=new JSONObject().put("url","https://github.com/go1sk1/carrot-wip-yolo26s/releases/download/carrot-v5-viewer-v"+name+"/CarrotV5Viewer-"+name+".apk")
            .put("bytes",apk.length()).put("sha256",sha.toString()).put("signer_sha256","c4d51c757562a088b90ae2626bf3d2cb62e2ffa92b92c84a6e55a973dad784dc");
        JSONObject feed=new JSONObject().put("schema",1).put("package",ctx.getPackageName()).put("version",name).put("version_code",code).put("apk",file);
        Method validate=update.getDeclaredMethod("validate",Context.class,release,File.class,long.class);validate.setAccessible(true);
        validate.invoke(null,ctx,create.newInstance(feed),apk,code-1);check(true,"signed package and matching hash accepted");
        android.net.Uri uri=android.net.Uri.parse("content://kr.carrot.v5viewer.update/CarrotV5Viewer.apk");
        File copy=new File(ctx.getCacheDir(),"verified-v5.apk");
        java.nio.file.Files.copy(apk.toPath(),copy.toPath(),java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        try(InputStream in=ctx.getContentResolver().openInputStream(uri)){
            check(in!=null&&in.read()==80,"Android installer stream contains the APK");
        }finally{copy.delete();}
        try{ctx.getContentResolver().openInputStream(android.net.Uri.withAppendedPath(uri,"other"));throw new AssertionError("URI validation");}
        catch(FileNotFoundException ok){check(true,"provider refuses arbitrary paths");}
        try{validate.invoke(null,ctx,create.newInstance(feed),apk,code);throw new AssertionError("same version");}
        catch(InvocationTargetException e){check(e.getCause() instanceof SecurityException,"same version blocked");}
        file.put("sha256",new String(new char[64]).replace((char)0,'0'));
        try{validate.invoke(null,ctx,create.newInstance(feed),apk,code-1);throw new AssertionError("hash");}
        catch(InvocationTargetException e){check(e.getCause() instanceof SecurityException,"incorrect hash blocked");}
        file.put("url","http://invalid.example/download.apk");
        try{create.newInstance(feed);throw new AssertionError("download site");}
        catch(InvocationTargetException e){check(e.getCause() instanceof SecurityException,"external download address blocked");}
        android.app.job.JobScheduler jobs=ctx.getSystemService(android.app.job.JobScheduler.class);
        android.app.job.JobInfo job=jobs.getPendingJob(5601);
        check(job!=null&&job.isPeriodic()&&job.isPersisted()&&job.getIntervalMillis()==6*3600000L,"periodic automatic update enabled by default");
        waitJs("document.getElementById('app-version').textContent.includes('자동 업데이트')","automatic update status in settings");
        press("appupdate");click("자동 업데이트 끄기");
        check(jobs.getPendingJob(5601)==null&&jobs.getPendingJob(5602)==null,"disabled updates cancel both jobs");
        click("자동 업데이트 켜기");click("닫기");
        check(jobs.getPendingJob(5601)!=null,"automatic updates can resume");
    }
    JSONObject request(String path)throws Exception{
        HttpURLConnection c=(HttpURLConnection)new URL(fixture+path).openConnection();c.setConnectTimeout(2000);c.setReadTimeout(2000);
        try(InputStream in=c.getInputStream();ByteArrayOutputStream out=new ByteArrayOutputStream()){
            byte[] b=new byte[4096];int n;while((n=in.read(b))!=-1)out.write(b,0,n);return new JSONObject(out.toString("UTF-8"));
        }finally{c.disconnect();}
    }
    String js(String script)throws Exception{
        CountDownLatch ready=new CountDownLatch(1);AtomicReference<String> value=new AtomicReference<>();
        runOnMainSync(()->web.evaluateJavascript(script,s->{value.set(s);ready.countDown();}));
        if(!ready.await(5,TimeUnit.SECONDS))throw new AssertionError("JS callback");return new JSONTokener(value.get()).nextValue().toString();
    }
    void waitJs(String expression,String label)throws Exception{
        long deadline=SystemClock.uptimeMillis()+15000;
        while(SystemClock.uptimeMillis()<deadline){if("true".equals(js(expression))){check(true,label);return;}SystemClock.sleep(100);}
        throw new AssertionError(label+": "+js("document.body.innerText"));
    }
    void screenshot(String name)throws Exception{
        SystemClock.sleep(300);
        try(FileOutputStream out=new FileOutputStream(new File(getTargetContext().getExternalFilesDir(null),name+".png"))){
            android.graphics.Bitmap screenshot=getUiAutomation().takeScreenshot();check(screenshot.compress(android.graphics.Bitmap.CompressFormat.PNG,100,out),name+" captured");screenshot.recycle();
        }
    }
    Object field(String name)throws Exception{
        Field f=activity.getClass().getDeclaredField(name);f.setAccessible(true);return f.get(activity);
    }
    void press(String id)throws Exception{js("document.getElementById('"+id+"').click();true");SystemClock.sleep(270);}
    // Opt in after publishing. This uses the production HTTPS/redirect and archive validation paths.
    void publishedRelease()throws Exception{
        Context ctx=getTargetContext();
        Class<?> update=Class.forName("kr.carrot.v5viewer.AppUpdate"),release=Class.forName("kr.carrot.v5viewer.AppUpdate$Release");
        Method latest=update.getDeclaredMethod("latest",Context.class);latest.setAccessible(true);
        Object r=latest.invoke(null,ctx);
        Field url=release.getDeclaredField("url"),size=release.getDeclaredField("size");
        url.setAccessible(true);size.setAccessible(true);
        Method fetch=update.getDeclaredMethod("fetch",Context.class,String.class,int.class);fetch.setAccessible(true);
        byte[] data=(byte[])fetch.invoke(null,ctx,url.get(r),size.get(r));
        File file=File.createTempFile("release-",".apk",ctx.getCacheDir());
        try{
            java.nio.file.Files.write(file.toPath(),data);
            Method validate=update.getDeclaredMethod("validate",Context.class,release,File.class,long.class);validate.setAccessible(true);
            validate.invoke(null,ctx,r,file,8L);
            check(data.length==size.getInt(r),"GitHub manifest, APK and release signature verified by installed app");
        }finally{file.delete();}
    }
    Object invokeCloud(Object obj,String name,Class<?>[] signature,Object... args)throws Exception{
        Method method=obj.getClass().getDeclaredMethod(name,signature);method.setAccessible(true);
        try{return method.invoke(obj,args);}catch(InvocationTargetException e){throw new Exception(e.getCause());}
    }
    private String enc(byte[] data){return Base64.getEncoder().encodeToString(data);}
    private String sha(byte[] data)throws Exception{
        StringBuilder s=new StringBuilder();
        for(byte b:MessageDigest.getInstance("SHA-256").digest(data))s.append(String.format(Locale.US,"%02x",b&255));
        return s.toString();
    }
    private byte[] sample(KeyPair key,String id,long ms)throws Exception{
        JSONObject info=new JSONObject().put("format",5).put("id",id).put("ms",ms).put("bytes",256)
            .put("drives",3).put("turns",14).put("courses",6).put("paired",123);
        ByteArrayOutputStream data=new ByteArrayOutputStream();
        data.write((info+"\n").getBytes("UTF-8"));data.write(new byte[28+256]);
        Signature sig=Signature.getInstance("SHA256withECDSA");sig.initSign(key.getPrivate());
        sig.update("carrot-private-model-v1\n".getBytes("UTF-8"));sig.update(data.toByteArray());
        ByteArrayOutputStream packet=new ByteArrayOutputStream();
        packet.write((enc(sig.sign())+"\n").getBytes("UTF-8"));data.writeTo(packet);return packet.toByteArray();
    }
    void phoneDeletionTrial(Object cloud,boolean seed)throws Exception{
        // Only create disposable, signed dummy packets on a fresh emulator.
        check("ranchu".equals(Build.HARDWARE)||"goldfish".equals(Build.HARDWARE),"emulator-only phone cache fixture");
        File dir=getTargetContext().getNoBackupFilesDir();
        File binding=new File(dir,"model-binding"),latest=new File(dir,"model-latest"),
            old=new File(dir,"model-selection"),index=new File(dir,"model-index");
        for(File f:dir.listFiles())if(f.getName().startsWith("model-"))throw new AssertionError("not an empty fixture");
        String key=(String)invokeCloud(cloud,"key",new Class<?>[]{});
        byte[] der=Base64.getDecoder().decode(key);
        String fp=sha(der),id=sha(new byte[]{1}),other=sha(new byte[]{2}),commit=id.substring(0,40);
        KeyPairGenerator generator=KeyPairGenerator.getInstance("EC");
        generator.initialize(new ECGenParameterSpec("secp256r1"));KeyPair signer=generator.generateKeyPair();
        JSONObject cfg=new JSONObject().put("reader","-----BEGIN RSA PRIVATE KEY----- TEST ONLY")
            .put("verify",enc(signer.getPublic().getEncoded())).put("repo","go1sk1/CarrotV5-Models");
        SecureRandom rng=new SecureRandom();byte[] aes=new byte[32],iv=new byte[12];rng.nextBytes(aes);rng.nextBytes(iv);
        Cipher rsa=Cipher.getInstance("RSA/ECB/OAEPWithSHA-256AndMGF1Padding");
        rsa.init(Cipher.ENCRYPT_MODE,KeyFactory.getInstance("RSA").generatePublic(new X509EncodedKeySpec(der)),
            new OAEPParameterSpec("SHA-256","MGF1",MGF1ParameterSpec.SHA1,PSource.PSpecified.DEFAULT));
        Cipher cipher=Cipher.getInstance("AES/GCM/NoPadding");
        cipher.init(Cipher.ENCRYPT_MODE,new SecretKeySpec(aes,"AES"),new GCMParameterSpec(128,iv));
        cipher.updateAAD(fp.getBytes("UTF-8"));ByteArrayOutputStream sealed=new ByteArrayOutputStream();
        sealed.write(iv);sealed.write(cipher.doFinal(cfg.toString().getBytes("UTF-8")));
        JSONObject envelope=new JSONObject().put("binding",fp).put("wrapped",enc(rsa.doFinal(aes))).put("sealed",enc(sealed.toByteArray()));
        byte[] prior=sample(signer,id,1798415160000L),newest=sample(signer,other,1798427700000L);
        JSONObject idx=new JSONObject().put("head",other.substring(0,40))
            .put("selection",new JSONObject().put("commit",commit).put("sha",sha(prior)))
            .put("latest",new JSONObject().put("commit",other.substring(0,40)).put("sha",sha(newest)))
            .put("refs",new JSONArray().put(new JSONObject().put("tag","1798415160000-"+id).put("commit",commit)));
        if(seed){
            invokeCloud(cloud,"register",new Class<?>[]{JSONObject.class},envelope);
            Files.write(latest.toPath(),newest);Files.write(index.toPath(),idx.toString().getBytes("UTF-8"));
            check(getTargetContext().getSharedPreferences("upgrade-test",0).edit()
                .putString("key",fp).putString("envelope",sha(Files.readAllBytes(binding.toPath())))
                .putString("cache",sha(newest)).commit(),"seed old signed app with encrypted test registration");
            return;
        }
        Constructor<?> dialog=Class.forName("kr.carrot.v5viewer.ModelDialog")
            .getDeclaredConstructor(Activity.class,String.class,java.util.function.BooleanSupplier.class);
        dialog.setAccessible(true);
        FutureTask<Dialog> create=new FutureTask<>(()->(Dialog)dialog.newInstance(activity,null,(java.util.function.BooleanSupplier)()->false));
        runOnMainSync(create);
        Dialog offline=create.get();
        try{
            invokeCloud(cloud,"register",new Class<?>[]{JSONObject.class},envelope);
            Files.write(old.toPath(),prior);Files.write(latest.toPath(),newest);Files.write(index.toPath(),idx.toString().getBytes("UTF-8"));
            for(String[] wrong:new String[][]{{other,commit},{id,other.substring(0,40)}}){
                try{
                    invokeCloud(cloud,"clearSelection",new Class<?>[]{String.class,String.class},wrong[0],wrong[1]);
                    throw new AssertionError("stale selection");
                }catch(Exception e){check(e.getCause() instanceof SecurityException&&old.isFile(),"changed selection is kept");}
            }
            runOnMainSync(offline::show);
            waitText("휴대폰에서 삭제");screenshot("phone-cache");
            click("휴대폰에서 삭제");waitText("휴대폰 사본을 삭제할까요?");click("취소");
            check(Arrays.equals(prior,Files.readAllBytes(old.toPath())),"cancel keeps verified phone cache");
            click("휴대폰에서 삭제");waitText("휴대폰 사본을 삭제할까요?");screenshot("phone-confirm");click("휴대폰에서 삭제");
            waitText("휴대폰에서 모델 "+id.substring(0,8)+" 사본을 삭제했습니다.");waitText("GitHub 최신 버전");
            JSONObject after=(JSONObject)invokeCloud(cloud,"index",new Class<?>[]{});
            idx.remove("selection");
            check(!old.exists()&&after.toString().equals(idx.toString())&&find("휴대폰에서 삭제",false)==null,
                "offline deletion preserves remote references and only removes selection");
            check(Arrays.equals(newest,Files.readAllBytes(latest.toPath()))&&binding.exists(),"latest bytes and pairing preserved");
            screenshot("phone-removed");
        }finally{
            runOnMainSync(offline::dismiss);
            for(File f:new File[]{old,latest,binding,index,recovery()})Files.deleteIfExists(f.toPath());
        }
    }
    private File recovery(){return new File(getTargetContext().getFilesDir(),"v5-reader.enc");}
    // Run seed on the previous release, then verify on the in-place update, on a dedicated emulator.
    private void upgradeTrial()throws Exception{
        check("ranchu".equals(Build.HARDWARE)||"goldfish".equals(Build.HARDWARE),"emulator-only update fixture");
        Context ctx=getTargetContext();
        Constructor<?> ctor=Class.forName("kr.carrot.v5viewer.ModelCloud").getDeclaredConstructor(Context.class);
        ctor.setAccessible(true);Object cloud=ctor.newInstance(ctx);
        if("seed".equals(upgrade)){phoneDeletionTrial(cloud,true);return;}
        SharedPreferences saved=ctx.getSharedPreferences("upgrade-test",0);
        String key=(String)invokeCloud(cloud,"key",new Class<?>[]{});
        check(sha(Base64.getDecoder().decode(key)).equals(saved.getString("key","")),"phone key unchanged across update");
        File dir=ctx.getNoBackupFilesDir(),binding=new File(dir,"model-binding"),latest=new File(dir,"model-latest");
        byte[] envelope=Files.readAllBytes(binding.toPath());
        check(sha(envelope).equals(saved.getString("envelope",""))&&sha(Files.readAllBytes(latest.toPath())).equals(saved.getString("cache","")),
            "encrypted reader and latest model unchanged");
        invokeCloud(cloud,"cached",new Class<?>[]{String.class},"latest");
        check(true,"previous release model still verifies");
        if("restore".equals(upgrade)){
            check(Arrays.equals(envelope,Files.readAllBytes(recovery().toPath())),"legacy envelope mirrored in private storage");
            Files.delete(binding.toPath());
            invokeCloud(cloud,"cached",new Class<?>[]{String.class},"latest");
            check(Arrays.equals(envelope,Files.readAllBytes(binding.toPath())),"missing envelope restored after verification");
            Files.write(binding.toPath(),new byte[]{0});
            invokeCloud(cloud,"cached",new Class<?>[]{String.class},"latest");
            check(Arrays.equals(envelope,Files.readAllBytes(binding.toPath())),"damaged envelope restored after verification");
            return;
        }
        boolean missing="missing".equals(upgrade),other="other".equals(upgrade);
        String owner=other?enc(new byte[]{1,2,3}):key;
        check(request("/__fixture/paired/"+owner.replace('+','-').replace('/','_')+"?history=1").getBoolean("fixture"),"loopback paired device");
        if(missing){Files.delete(binding.toPath());Files.deleteIfExists(recovery().toPath());}
        try{
            ctx.getSharedPreferences("comma-v5",0).edit().putString("origin",fixture).apply();
            Intent start=new Intent(Intent.ACTION_MAIN).setClassName(ctx.getPackageName(),"kr.carrot.v5viewer.MainActivity").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            activity=startActivitySync(start);web=(WebView)field("page");
            waitJs("document.getElementById('connection')?.textContent.includes('모의 입력')","fixture connected");
            press("preferences");press("models");
            if(other){
                waitText("다른 휴대폰이 등록되어 있습니다.");
                check(find("최신 버전으로 복귀",false)==null,"unrelated key cannot approve");
                return;
            }
            waitText("최신 버전으로 복귀");
            check(find("휴대폰 등록  ·  최초 1회 인증",false)==null,"no repeat phone enrollment");
            click("최신 버전으로 복귀");click("적용 확인");waitText("재부팅하시겠습니까?");
            check(true,"paired phone signed a model selection without a code");
            click("나중에");click("닫기");
        }finally{
            if(missing)Files.write(binding.toPath(),envelope);
            request("/__fixture/reset");
        }
    }
    // Loopback viewer plus an in-memory receipt server. No test uses the production POST endpoint.
    private void uploadTrial()throws Exception{
        Context ctx=getTargetContext();
        check("ranchu".equals(Build.HARDWARE)||"goldfish".equals(Build.HARDWARE),"emulator-only receipt test");
        Intent start=new Intent(Intent.ACTION_MAIN).setClassName(ctx.getPackageName(),"kr.carrot.v5viewer.MainActivity").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        activity=startActivitySync(start);web=(WebView)field("page");
        waitJs("!!window.CarrotPhone && !!window.CarrotTurnLab","Android dashboard ready");
        press("preferences");
        js("document.getElementById('send').scrollIntoView({block:'center'});true");
        Class<?> reportClass=Class.forName("kr.carrot.v5viewer.Report"),
            progress=Class.forName(reportClass.getName()+"$Progress"), sender=Class.forName(reportClass.getName()+"$Sender"),
            state=Class.forName(reportClass.getName()+"$State"),part=Class.forName(reportClass.getName()+"$Part");
        Method prepare=reportClass.getDeclaredMethod("prepare",File.class,List.class,String.class,String.class,long.class,progress);
        Method deliver=reportClass.getDeclaredMethod("deliver",File.class,SharedPreferences.class,sender,progress);
        Method written=part.getDeclaredMethod("written",int.class);
        Method json=state.getDeclaredMethod("json",long.class);
        for(Method m:new Method[]{prepare,deliver,written,json})m.setAccessible(true);
        SharedPreferences p=ctx.getSharedPreferences("receipt-test",0);p.edit().clear().commit();
        File tmp=new File(ctx.getCacheDir(),"mock-report.zip"),source=new File(ctx.getCacheDir(),"0000000000000001.jsonl");
        List<String> phases=new ArrayList<>();
        long began=SystemClock.elapsedRealtime();
        Object progressSink=java.lang.reflect.Proxy.newProxyInstance(progress.getClassLoader(),new Class[]{progress},(self,m,args)->{
            JSONObject row=(JSONObject)json.invoke(args[0],began);
            String phase=row.getString("phase");phases.add(phase);
            js("window.CarrotPhone({busy:true,transfer:"+row+"});true");
            return null;
        });
        int[] calls={0},total={0},cursor={0};String[] sent={null};
        Object fake=java.lang.reflect.Proxy.newProxyInstance(sender.getClassLoader(),new Class[]{sender},(self,m,args)->{
            byte[] body=(byte[])args[0];
            JSONObject q=new JSONObject(new String(body,"UTF-8"));
            int offset=q.getInt("start"),end=offset+q.getJSONArray("parts").length();
            if(offset==0)total[0]=new JSONObject(q.getString("manifest_json")).getJSONArray("batches").length();
            String id=q.getString("id");
            written.invoke(args[1],body.length/2);written.invoke(args[1],body.length);
            if(++calls[0]==1){sent[0]=sha(body);return new JSONObject().put("code","BUSY").put("retry",true);}
            if(calls[0]==2){
                check(sent[0].equals(sha(body))&&offset==0&&end<total[0],"busy retry keeps exact request");
                cursor[0]=end;
            }
            if(calls[0]==3){
                String clock=js("document.getElementById('transfer-time').textContent");
                SystemClock.sleep(1300);
                check(!clock.equals(js("document.getElementById('transfer-time').textContent")),"elapsed clock advances while server processes");
                check(js("document.getElementById('transfer-ack').innerText").contains("서버 확인 "+offset+" / "+total[0]),"only acknowledged batches counted");
                screenshot("upload-wait");
                return new JSONObject().put("code","RATE_LIMIT").put("retry",true).put("retry_after_seconds",3600);
            }
            if(calls[0]==4)check(offset==cursor[0],"resumes at confirmed batch");
            return new JSONObject().put("schema",5).put("ok",true).put("receipt","CC-"+id.substring(0,16))
                .put("id",id).put("start",offset).put("end",end).put("total",total[0]).put("complete",end==total[0]&&calls[0]!=4);
        });
        try{
            byte[] noise=new byte[2200000];new Random(1).nextBytes(noise);
            Files.write(source.toPath(),Base64.getEncoder().encode(noise));
            prepare.invoke(null,tmp,Collections.singletonList(source),"012345","12345678901234567890123456789012",System.currentTimeMillis(),progressSink);
            for(int n=0;n<2;n++){
                try{deliver.invoke(null,tmp,p,fake,progressSink);throw new AssertionError("false receipt");}
                catch(InvocationTargetException expected){
                    check(expected.getCause() instanceof IOException&&!p.contains("receipt")&&p.getInt("next",-1)==cursor[0],
                        n==0?"rate limit preserves progress":"missing completion cannot produce a receipt");
                }
            }
            check("012345".equals(deliver.invoke(null,tmp,p,fake,progressSink))&&!p.contains("next")&&p.contains("full"),"receipt only after final confirmation");
            check(phases.containsAll(Arrays.asList("prepare","upload","waiting","retry")),"all upload stages reported");
            js("window.CarrotPhone({busy:false,transfer:{phase:'done',title:'전송 완료',detail:'접수번호 012345',elapsed:140000}});true");
            check("100".equals(js("document.getElementById('transfer-track').getAttribute('aria-valuenow')")),"completed progress accessible");
            js("window.CarrotPhone({busy:false,transfer:{phase:'paused',title:'전송 일시 중지',detail:'인터넷 연결을 확인하고 다시 시도하세요.',acked:3,total:7}});true");
            check(js("document.getElementById('send').innerText").contains("이어서 전송"),"resume action visible");
            screenshot("upload-paused");
        }finally{tmp.delete();source.delete();p.edit().clear().commit();}
    }
    void cloud()throws Exception{
        Context ctx=getTargetContext();
        Constructor<?> ctor=Class.forName("kr.carrot.v5viewer.ModelCloud").getDeclaredConstructor(Context.class);
        ctor.setAccessible(true);
        Object obj=ctor.newInstance(ctx);
        if(cloudTest.equals("public")){
            report.append("PUBLIC ").append(invokeCloud(obj,"key",new Class<?>[]{})).append('\n');return;
        }
        File base=ctx.getExternalFilesDir(null);
        if(cloudTest.equals("fetch")){
            File envelope=new File(base,"wrapped-test.json");
            JSONObject encrypted=new JSONObject(new String(java.nio.file.Files.readAllBytes(envelope.toPath()),"UTF-8"));
            invokeCloud(obj,"register",new Class<?>[]{JSONObject.class},encrypted);
            check(envelope.delete(),"removed temporary test envelope");
            JSONObject latest=(JSONObject)invokeCloud(obj,"fetch",new Class<?>[]{Context.class,String.class},ctx,null);
            check(latest.getInt("bytes")>0&&latest.getString("commit").length()==40,"private GitHub download verified");
            JSONObject index=(JSONObject)invokeCloud(obj,"index",new Class<?>[]{});
            JSONArray refs=index.getJSONArray("refs");
            check(refs.length()>=2,"dated private versions");
            JSONObject old=(JSONObject)invokeCloud(obj,"fetch",new Class<?>[]{Context.class,String.class},ctx,
                refs.getJSONObject(refs.length()-1).getString("tag"));
            check(!old.getString("id").equals(latest.getString("id")),"previous version download");
        }
        JSONObject cache=(JSONObject)invokeCloud(obj,"cached",new Class<?>[]{String.class},"latest");
        check(cache.getInt("bytes")>0,"verified offline model");
        JSONObject signed=(JSONObject)invokeCloud(obj,"signed",new Class<?>[]{String.class,String.class,JSONObject.class},
            "0123456789abcdef0123456789abcdef","0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",cache);
        check(signed.getString("signature").length()==344&&signed.getString("packet").length()>1000,
            "Keystore signature for offline installation");
        try(FileOutputStream out=new FileOutputStream(new File(base,"proof-test.json"))){
            out.write(signed.toString().getBytes("UTF-8"));
        }
    }
    // Run on a dedicated emulator against latency_fixture.py. Watch actual DOM
    // changes, including a low-rate visible-to-empty transition between responses.
    long accepted()throws Exception{
        Object feed=field("feed");
        Field count=feed.getClass().getDeclaredField("accepted");count.setAccessible(true);
        synchronized(feed){return count.getLong(feed);}
    }
    void latencyTrial()throws Exception{
        boolean renew="renew".equals(latency),plain="plain".equals(latency),classic="classic".equals(latency);
        boolean stream=!"snapshot".equals(latency),park="park".equals(latency),oldFast="legacy20".equals(latency);
        check(!stream||"stream".equals(latency)||"motion".equals(latency)||classic||renew||plain||park||oldFast,"fixture mode");
        request("/__fixture/latency/"+(renew||plain?"stream":latency));
        getTargetContext().getSharedPreferences("comma-v5",0).edit()
            .putString("origin",fixture).putBoolean("collect",!plain).apply();
        Intent start=new Intent(Intent.ACTION_MAIN).setClassName("kr.carrot.v5viewer","kr.carrot.v5viewer.MainActivity").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        activity=startActivitySync(start);web=(WebView)field("page");
        waitJs("!!document.getElementById('connection') && document.getElementById('connection').innerText.includes('모의 입력')","synthetic source");
        SystemClock.sleep(700);
        js("(()=>{const el=id=>document.getElementById(id);window.trace=[];"+
            "window.arrivals=[];const api=window.CarrotTurnLab,orig=api.push;api.push=(s,n,t,more)=>{"+
            "arrivals.push([Math.round(performance.now()),s.state,Math.round(t),s.vehicle?.stamp_ns,s.data?.frame]);orig(s,n,t,more);};"+
            "function log(){trace.push([Math.round(performance.now()),el('empty').hidden,el('speed').textContent,el('steering').textContent,el('vehicle').dataset.mode,el('stage').textContent,el('reason').textContent]);}"+
            "window.monitor=new MutationObserver(log);monitor.observe(el('empty'),{attributes:true,attributeFilter:['hidden']});"+
            "for(const id of ['speed','steering','stage','reason'])monitor.observe(el(id),{childList:true});log();return true;})()");
        long startId=accepted(),startAt=SystemClock.elapsedRealtime();
        SystemClock.sleep(renew?34500:8000);
        long samples=accepted()-startId,duration=SystemClock.elapsedRealtime()-startAt;
        report.append("native_samples=").append(samples).append(" duration_ms=").append(duration).append('\n');
        String arrivals=js("JSON.stringify(arrivals)");
        try(FileOutputStream out=new FileOutputStream(new File(getTargetContext().getExternalFilesDir(null),"arrivals.json"))){
            out.write(arrivals.getBytes("UTF-8"));
        }
        String raw=js("(()=>{monitor.disconnect();return JSON.stringify(trace)})()");
        JSONArray trace=new JSONArray(raw);
        try(FileOutputStream out=new FileOutputStream(new File(getTargetContext().getExternalFilesDir(null),"latency.json"))){
            out.write(raw.getBytes("UTF-8"));
        }
        int changes=0,blank=0,switches=0;
        for(int i=0;i<trace.length();i++){
            JSONArray row=trace.getJSONArray(i);
            if(!row.getBoolean(1)||"—".equals(row.getString(2))||"—".equals(row.getString(3)))blank++;
            if(i>0&&!row.getString(3).equals(trace.getJSONArray(i-1).getString(3)))changes++;
            if(i>0&&!row.getString(5).equals(trace.getJSONArray(i-1).getString(5)))switches++;
            if("applied".equals(row.getString(4)))throw new AssertionError("false confirmation");
        }
        report.append("transport=").append(latency).append(" changes=").append(changes).append(" blank=").append(blank).append('\n');
        report.append("status_changes=").append(switches).append('\n');
        screenshot("latency-"+latency);
        int code=getTargetContext().getPackageManager().getPackageInfo("kr.carrot.v5viewer",0).versionCode;
        boolean fast=code>=7&&stream&&!classic;
        check(fast==arrivals.contains("\"instruments\""),"negotiated instrument rate");
        if(fast)check(samples*28>=duration,"average native interval below 28 ms");
        if(code>=8&&fast&&!oldFast)check(samples*14>=duration,"negotiated 10 ms instrument stream");
        if(park){
            if(code>=8){
                check(switches==0&&blank==0,"no parked status flicker or gaps");
                check("조향 대기".equals(trace.getJSONArray(0).getString(5))&&"횡제어 비활성".equals(trace.getJSONArray(0).getString(6)),"fresh disabled controls");
                check("0.0".equals(trace.getJSONArray(0).getString(2))&&"-0.7".equals(trace.getJSONArray(0).getString(3)),"parked measurements unchanged");
            }
            return;
        }
        if(fast)check(changes>=(renew?800:200),"measured instruments update faster than model frames");
        if(code>=6){
            check(blank==0,"no blank DOM state during steady delayed delivery");
            File[] blocks=new File(getTargetContext().getFilesDir(),"drives").listFiles();
            if(plain){check(blocks==null||blocks.length==0,"no journal without opt in");return;}
            Arrays.sort(blocks);
            String last="";
            try(BufferedReader reader=new BufferedReader(new InputStreamReader(new FileInputStream(blocks[blocks.length-1]),"UTF-8"))){
                for(String line;(line=reader.readLine())!=null;)last=line;
            }
            JSONObject row=new JSONObject(last);
            check((stream?"stream":"snapshot").equals(row.getString("transport")),"expected transport stayed active");
            check(row.getJSONObject("snapshot").getJSONObject("comparison").getString("padding").length()==4800,"full journal preserved");
            check(changes>=70,"at least 70 measured updates");
        }
    }
    @Override public void onStart(){
        Bundle result=new Bundle();
        try{
            if(upgrade!=null){
                if("upload".equals(upgrade))uploadTrial();else upgradeTrial();
                result.putString("report",report.toString());finish(Activity.RESULT_OK,result);return;
            }
            if(latency!=null){latencyTrial();result.putString("report",report.toString());finish(Activity.RESULT_OK,result);return;}
            if(cloudTest!=null){cloud();result.putString("report",report.toString());finish(Activity.RESULT_OK,result);return;}
            if(verifyRelease){
                publishedRelease();result.putString("report",report.toString());finish(Activity.RESULT_OK,result);return;
            }
            request("/__fixture/reset");request("/__fixture/mode/proposal");
            android.content.pm.PackageInfo pkg=getTargetContext().getPackageManager().getPackageInfo("kr.carrot.v5viewer",android.content.pm.PackageManager.GET_ACTIVITIES|android.content.pm.PackageManager.GET_PERMISSIONS);
            check("0.6.1".equals(pkg.versionName)&&pkg.versionCode==11,"dedicated APK version");
            check(pkg.activities.length==1&&pkg.activities[0].name.equals("kr.carrot.v5viewer.MainActivity"),"only Comma Activity is packaged");
            check(pkg.requestedPermissions.length==5&&Arrays.asList(pkg.requestedPermissions).containsAll(Arrays.asList(
                "android.permission.REQUEST_INSTALL_PACKAGES","android.permission.UPDATE_PACKAGES_WITHOUT_USER_ACTION",
                "android.permission.RECEIVE_BOOT_COMPLETED")),"network and Android self-update permissions");
            Method normalize=Class.forName("kr.carrot.v5viewer.Address").getDeclaredMethod("origin",String.class);normalize.setAccessible(true);
            check("http://192.168.60.1:7000".equals(normalize.invoke(null,"192.168.60.1")),"private address canonicalization");
            for(String bad:new String[]{"http://8.8.8.8:7000","http://127.0.0.1:7000","http://192.168.1.2:8787","http://user@192.168.1.2:7000","http://192.168.1.2:7000/?control=1","file:///sdcard/test","https://example.com"})
                check(normalize.invoke(null,bad)==null,"invalid direct address rejected: "+bad);
            Intent start=new Intent(Intent.ACTION_MAIN).setClassName("kr.carrot.v5viewer","kr.carrot.v5viewer.MainActivity").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);

            activity=startActivitySync(start);SystemClock.sleep(750);web=(WebView)field("page");
            waitJs("location.pathname==='/turnlab/' && !!window.CarrotTurnLab","signed dashboard opened");
            check(js("document.body.innerText").indexOf("젯슨")==-1,"comparison has no Jetson UI");
            runOnMainSync(()->check(!web.getSettings().getAllowFileAccess()&&!web.getSettings().getAllowContentAccess(),"local file access disabled"));
            check("false".equals(js("!!window.Android")),"no privileged JavaScript bridge");
            waitJs("document.getElementById('empty').hidden && document.getElementById('connection').textContent.includes('모의 입력')","auto-connected on local network");
            waitJs("document.getElementById('vehicle').dataset.mode==='native'","proposal alone remains blue");
            report.append("Initial wheel ").append(js("document.querySelector('.wheel').style.transform")).append('\n');
            waitJs("document.querySelector('.wheel').style.transform==='rotate(65deg)'","wheel shows measured right turn");
            waitJs("getComputedStyle(document.querySelector('.wheel')).color==='rgb(91, 196, 255)'","blue steering color");
            check(js("document.getElementById('direction').innerText").contains("없이"),"real indicator remains off");
            screenshot("native");
            request("/__fixture/mode/road");
            waitJs("document.getElementById('comparison').textContent.includes('도로 정보 부족') && document.getElementById('proposal-mark').hidden && document.getElementById('shift').textContent==='—' && document.getElementById('vehicle').dataset.mode==='native'","held legacy paths remain blue with no proposal");
            screenshot("road-hold");
            request("/__fixture/mode/applied");waitJs("document.getElementById('vehicle').dataset.mode==='applied'","published-target status is separate");
            waitJs("getComputedStyle(document.querySelector('.wheel')).color==='rgb(255, 173, 82)'","orange steering color");
            String expected=String.format(Locale.US,"%.1f",100*request("/api/turnlab/state").getJSONObject("data").getDouble("peak_m"));
            waitJs("document.getElementById('shift').textContent==='"+expected+"'","original correction is not attenuated");
            waitJs("!document.getElementById('proposal-mark').hidden && document.getElementById('comparison').textContent.includes('보정 제안')","actual proposal returns");
            screenshot("active");
            request("/__fixture/mode/idle");waitJs("document.getElementById('vehicle').dataset.mode==='idle'","deactivated lateral shows neutral");
            screenshot("idle");
            request("/__fixture/mode/frozen");waitJs("!document.getElementById('empty').hidden","stale geometry disappears");
            request("/__fixture/mode/proposal");waitJs("document.getElementById('empty').hidden","fresh data returns");
            press("preferences");waitJs("!document.getElementById('settings').hidden","settings opens");
            check(js("document.getElementById('ip').value").equals("10.0.2.2"),"resolved private IPv4 address");
            screenshot("settings");
            check(js("document.getElementById('app-version').innerText").contains("0.6.1"),"update entry shows installed app");
            updateValidation();
            enrollmentTrial();
            request("/__fixture/reset");
            check(js("document.querySelector('#models small').textContent").contains("PC 새 결과 확인"),"PC result entry");
            press("models");waitText("새 PC 학습 결과");waitText("콤마에 적용");screenshot("pc-result");
            click("콤마에 적용");waitText("변경 확인");screenshot("pc-confirm");enterCode("111111");
            waitText("번호가 일치하지 않습니다. 새로고침하고 모델을 다시 선택하세요.");
            click("새로고침");waitText("새 PC 학습 결과");click("콤마에 적용");enterCode("012345");
            waitText("재부팅하시겠습니까?");screenshot("reboot-prompt");click("나중에");
            waitText("재부팅 대기");waitDetail("현재 선택");screenshot("queued");
            click("새로고침");waitText("재부팅 대기");
            check(find("삭제",false)==null,"no delete for queued or current");
            JSONObject state=request("/__fixture/power/status");
            check(state.getString("current").startsWith("a")&&state.getString("queued").startsWith("b"),"later keeps active bytes and queue");
            click("재부팅 대기");enterCode("012345");click("지금 재부팅");
            waitText("변경 예약을 유지합니다. 시동과 주행보조를 끈 뒤 재부팅하세요.");screenshot("reboot-blocked");
            waitDetail("예약 취소");click("예약 취소");enterCode("012345");waitText("최신 버전으로 복귀");
            check(request("/__fixture/power/status").isNull("queued"),"authenticated cancellation");
            click("최신 버전으로 복귀");enterCode("012345");waitText("재부팅하시겠습니까?");
            request("/__fixture/power/parked");click("지금 재부팅");
            waitText("콤마에 재부팅을 요청했습니다. 다시 연결한 뒤 현재 모델을 확인하세요.");
            click("새로고침");waitDetail("이 버전으로 롤백");screenshot("model-list");
            click("이 버전으로 롤백");waitText("변경 확인");screenshot("confirm");enterCode("111111");
            waitText("번호가 일치하지 않습니다. 새로고침하고 모델을 다시 선택하세요.");
            click("새로고침");waitDetail("이 버전으로 롤백");click("이 버전으로 롤백");enterCode("012345");
            click("나중에");waitDetail("재부팅 대기");request("/__fixture/power/restart");click("새로고침");
            waitText("최신 버전으로 복귀");screenshot("restored");
            click("최신 버전으로 복귀");enterCode("012345");click("지금 재부팅");
            waitText("콤마에 재부팅을 요청했습니다. 다시 연결한 뒤 현재 모델을 확인하세요.");
            click("새로고침");
            waitText("최신  ·  모델 bbbbbbbb  ·  커밋 cccccccc  ·  502.5 KiB");
            waitText("3초 위치 오차   1.530 → 1.480 m   ·   3.27% 감소");
            waitDetail("학습 상세 보기  ▾");click("학습 상세 보기  ▾");waitDetail("1초 핸들각 오차   16.262 → 15.865 °   ·   2.44% 감소");screenshot("details");
            click("새로고침");waitText("3초 위치 오차   1.530 → 1.480 m   ·   3.27% 감소");
            request("/__fixture/power/legacy");click("새로고침");
            waitText("이전 모델 삭제는 콤마를 업데이트하고 재부팅한 뒤 사용할 수 있습니다.");
            check(find("삭제",false)==null,"old Comma hides removal");
            request("/__fixture/power/modern");click("새로고침");deletionTrial(false);
            click("닫기");
            File binding=new File(getTargetContext().getNoBackupFilesDir(),"model-binding");
            if(binding.isFile()){
                Constructor<?> ctor=Class.forName("kr.carrot.v5viewer.ModelCloud").getDeclaredConstructor(Context.class);
                ctor.setAccessible(true);
                String key=(String)invokeCloud(ctor.newInstance(getTargetContext()),"key",new Class<?>[]{});
                check(request("/__fixture/paired/"+key.replace('+','-').replace('/','_')).getBoolean("fixture"),"paired loopback only");
                press("models");waitText("GitHub 최신 버전");screenshot("github-offer");
                click("콤마에 적용");click("적용 확인");click("나중에");request("/__fixture/power/restart");click("새로고침");waitText("이 버전으로 롤백");
                click("이 버전으로 롤백");click("적용 확인");click("나중에");request("/__fixture/power/restart");click("새로고침");waitText("최신 버전으로 복귀");
                click("최신 버전으로 복귀");click("적용 확인");click("나중에");request("/__fixture/power/restart");click("새로고침");waitText("이 버전으로 롤백");
                click("학습 상세 보기  ▾");screenshot("github-restored");
                check(true,"paired offline approval, rollback and return without code");
                click("닫기");request("/__fixture/reset");
            }else{
                // Test local history signatures with the emulator Keystore. No private GitHub account.
                Constructor<?> ctor=Class.forName("kr.carrot.v5viewer.ModelCloud").getDeclaredConstructor(Context.class);
                ctor.setAccessible(true);
                String key=(String)invokeCloud(ctor.newInstance(getTargetContext()),"key",new Class<?>[]{});
                check(request("/__fixture/paired/"+key.replace('+','-').replace('/','_')+"?history=1").getBoolean("fixture"),"paired history fixture");
                check(!binding.exists(),"signature-only approval does not require a download marker");
                try{
                    press("models");click("최신 버전으로 복귀");click("적용 확인");
                    waitText("재부팅하시겠습니까?");click("나중에");waitText("재부팅 대기");
                    click("재부팅 대기");request("/__fixture/power/parked");click("지금 재부팅");
                    waitText("콤마에 재부팅을 요청했습니다. 다시 연결한 뒤 현재 모델을 확인하세요.");
                    click("새로고침");deletionTrial(true);click("닫기");
                }finally{request("/__fixture/reset");}
                phoneDeletionTrial(ctor.newInstance(getTargetContext()),false);
            }
            SharedPreferences prefs=getTargetContext().getSharedPreferences("comma-v5",0);
            press("collect");check(!prefs.getBoolean("collect",true),"diagnostic recording can be stopped");
            press("collect");check(prefs.getBoolean("collect",false),"diagnostic recording can resume");
            press("auto");check(!prefs.getBoolean("auto",true),"automatic search can be disabled");
            press("auto");
            press("find");waitJs("document.getElementById('scan-note').textContent.includes('연결됨')","on-demand match on port 7000");
            press("back");waitJs("document.getElementById('settings').hidden","settings back to paths");
            press("carrot");long until=SystemClock.uptimeMillis()+8000;
            while(field("carrot")==null&&SystemClock.uptimeMillis()<until)SystemClock.sleep(100);
            check(field("carrot")!=null,"Carrot web opens inside native panel");
            WebView dashboard=web;web=(WebView)field("carrot");
            waitJs("location.href==='http://10.0.2.2:7000/#/settings'","settings hash on selected Comma");
            check("false".equals(js("!!window.CarrotTurnLab||!!window.Android")),"external web has no viewer privileges");
            click("‹  뒤로가기");web=dashboard;check(field("carrot")==null,"fixed back button exits web");
            waitJs("document.getElementById('empty').hidden","dashboard returns");
            press("preferences");runOnMainSync(()->activity.onBackPressed());
            waitJs("document.getElementById('settings').hidden","system back exits settings");
            check("http://10.0.2.2:7000".equals(prefs.getString("origin","")),"only Comma address is saved");
            File dir=new File(getTargetContext().getFilesDir(),"drives");
            check(dir.listFiles()!=null&&dir.listFiles().length>0&&dir.listFiles()[0].length()>0,"real private journal contains synthetic drive");
            request("/__fixture/mode/error");
            waitJs("!document.getElementById('empty').hidden && document.getElementById('vehicle').dataset.mode==='idle'","network loss clears angles and paths");
            request("/__fixture/mode/proposal");waitJs("document.getElementById('empty').hidden","recovery replots");
            result.putString("report",report.toString());result.putInt("checks",checks);finish(Activity.RESULT_OK,result);
        }catch(Throwable error){result.putString("report",report.toString());result.putString("failure",error.toString()+" "+error.getCause());finish(Activity.RESULT_CANCELED,result);}
    }
}
