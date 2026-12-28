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
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicReference;
import org.json.*;

/** Test emulator only. Every displayed road sample is explicitly synthetic. */
public final class V5Instrumentation extends Instrumentation {
    int checks;Activity activity;WebView web;StringBuilder report=new StringBuilder();
    @Override public void onCreate(Bundle args){super.onCreate(args);start();}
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
    JSONObject request(String path)throws Exception{
        HttpURLConnection c=(HttpURLConnection)new URL("http://10.0.2.2:7000"+path).openConnection();c.setConnectTimeout(2000);c.setReadTimeout(2000);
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
    @Override public void onStart(){
        Bundle result=new Bundle();
        try{
            request("/__fixture/mode/proposal");
            android.content.pm.PackageInfo pkg=getTargetContext().getPackageManager().getPackageInfo("kr.carrot.v5viewer",android.content.pm.PackageManager.GET_ACTIVITIES|android.content.pm.PackageManager.GET_PERMISSIONS);
            check("0.1.0".equals(pkg.versionName),"dedicated APK version");
            check(pkg.activities.length==1&&pkg.activities[0].name.equals("kr.carrot.v5viewer.MainActivity"),"only Comma Activity is packaged");
            check(pkg.requestedPermissions.length==2,"only Internet and network-state permissions");
            Method normalize=Class.forName("kr.carrot.v5viewer.Address").getDeclaredMethod("origin",String.class);normalize.setAccessible(true);
            check("http://192.168.60.1:7000".equals(normalize.invoke(null,"192.168.60.1")),"private address canonicalization");
            for(String bad:new String[]{"http://8.8.8.8:7000","http://127.0.0.1:7000","http://192.168.1.2:8787","http://user@192.168.1.2:7000","http://192.168.1.2:7000/?control=1","file:///sdcard/test","https://example.com"})
                check(normalize.invoke(null,bad)==null,"invalid direct address rejected: "+bad);
            Intent start=new Intent(Intent.ACTION_MAIN).setClassName("kr.carrot.v5viewer","kr.carrot.v5viewer.MainActivity").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            activity=startActivitySync(start);SystemClock.sleep(500);click("콤마 연결");
            AccessibilityNodeInfo edit=find("",true);check(edit!=null,"Comma-only IP form");Bundle text=new Bundle();
            text.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE,"10.0.2.2");check(edit.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT,text),"IP input");
            click("연결 · 경로 비교");Field page=activity.getClass().getDeclaredField("page");page.setAccessible(true);web=(WebView)page.get(activity);
            waitJs("location.pathname==='/turnlab/' && !!document.getElementById('paths')","direct comparison opened");
            waitJs("document.getElementById('empty').hidden && document.getElementById('connection').textContent.includes('모의 입력')","labelled synthetic paired paths");
            check(js("document.body.innerText").indexOf("젯슨")==-1,"comparison has no Jetson UI");
            waitJs("document.getElementById('stage').textContent.includes('반영 미확인')","proposal stays unconfirmed");
            runOnMainSync(()->check(!web.getSettings().getAllowFileAccess()&&!web.getSettings().getAllowContentAccess(),"local file access disabled"));
            check("false".equals(js("!!window.Android")),"no privileged JavaScript bridge");
            request("/__fixture/mode/applied");waitJs("document.getElementById('stage').textContent==='조향목표 반영'","published-target status is separate");
            String expected=String.format(Locale.US,"%.1f",100*request("/api/turnlab/state").getJSONObject("data").getDouble("peak_m"));
            waitJs("document.getElementById('shift').textContent==='"+expected+"'","original correction is not attenuated");
            try(FileOutputStream out=new FileOutputStream(new File(getTargetContext().getExternalFilesDir(null),"v5-comparison.png"))){
                android.graphics.Bitmap screenshot=getUiAutomation().takeScreenshot();check(screenshot.compress(android.graphics.Bitmap.CompressFormat.PNG,100,out),"screenshot captured");screenshot.recycle();
            }
            request("/__fixture/mode/frozen");waitJs("!document.getElementById('empty').hidden","stale geometry disappears");
            request("/__fixture/mode/error");waitJs("document.getElementById('connection').textContent==='연결 복구 중'","failed request clears geometry");
            request("/__fixture/mode/proposal");waitJs("document.getElementById('empty').hidden","connection automatically recovers");
            runOnMainSync(()->activity.moveTaskToBack(true));SystemClock.sleep(800);int before=request("/__fixture/stats").getInt("requests");
            SystemClock.sleep(700);check(request("/__fixture/stats").getInt("requests")==before,"background stops polling");
            getTargetContext().startActivity(start.addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT));SystemClock.sleep(600);
            waitJs("document.getElementById('empty').hidden","foreground resumes fresh polling");
            click("콤마 연결");SystemClock.sleep(700);int closed=request("/__fixture/stats").getInt("requests");SystemClock.sleep(500);
            check(request("/__fixture/stats").getInt("requests")==closed,"connection form stops polling");
            check("http://10.0.2.2:7000".equals(getTargetContext().getSharedPreferences("comma-v5",0).getString("origin","")),"only Comma address is saved");
            check(find("접속 주소 전환",false)==null&&find("젯슨 찾기",false)==null,"no legacy connection settings");
            result.putString("report",report.toString());result.putInt("checks",checks);finish(Activity.RESULT_OK,result);
        }catch(Throwable error){result.putString("report",report.toString());result.putString("failure",error.toString());finish(Activity.RESULT_CANCELED,result);}
    }
}
