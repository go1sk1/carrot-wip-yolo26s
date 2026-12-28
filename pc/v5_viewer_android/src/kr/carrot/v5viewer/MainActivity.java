package kr.carrot.v5viewer;

import android.app.*;
import android.content.*;
import android.graphics.Color;
import android.os.Bundle;
import android.view.*;
import android.webkit.*;
import android.widget.*;
import java.util.*;

/** Comma-only local viewer. No vehicle commands, camera capture or native JavaScript bridge. */
public final class MainActivity extends Activity {
    private FrameLayout content;
    private LinearLayout form;
    private WebView page;
    private EditText address;
    private TextView message;
    private String origin;
    private boolean paused=true,showing;
    private LanScanner.Cancellation scan;
    private int epoch;
    private static final int NAVY=0xff0b1824,MINT=0xff81dfcd;
    private int dp(int v){return Math.round(v*getResources().getDisplayMetrics().density);}
    private Button button(String text){Button b=new Button(this);b.setAllCaps(false);b.setText(text);b.setTextColor(0xff092a35);b.setBackgroundTintList(android.content.res.ColorStateList.valueOf(MINT));b.setMinHeight(dp(48));return b;}
    @Override public void onCreate(Bundle state){
        super.onCreate(state);getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout root=new LinearLayout(this);root.setOrientation(LinearLayout.VERTICAL);root.setBackgroundColor(NAVY);
        root.setOnApplyWindowInsetsListener((view,insets)->{
            view.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom());return insets;
        });
        LinearLayout bar=new LinearLayout(this);bar.setGravity(Gravity.CENTER_VERTICAL);bar.setPadding(dp(12),dp(5),dp(12),dp(5));
        Button connect=button("콤마 연결");connect.setOnClickListener(v->showConnections());bar.addView(connect);
        TextView title=new TextView(this);title.setText("캐롯 v5 경로뷰어");title.setTextSize(18);title.setTextColor(Color.WHITE);title.setGravity(Gravity.CENTER);
        bar.addView(title,new LinearLayout.LayoutParams(0,dp(50),1));
        TextView version=new TextView(this);version.setText("v0.1.0");version.setTextColor(MINT);bar.addView(version);
        root.addView(bar);content=new FrameLayout(this);root.addView(content,new LinearLayout.LayoutParams(-1,0,1));setContentView(root);
        makeForm();String saved=getSharedPreferences("comma-v5",0).getString("origin","");address.setText(saved);
        if(Address.origin(saved)!=null)open(saved);
    }
    private void makeForm(){
        form=new LinearLayout(this);form.setOrientation(LinearLayout.VERTICAL);form.setGravity(Gravity.CENTER);
        form.setPadding(dp(28),dp(20),dp(28),dp(20));
        TextView title=new TextView(this);title.setText("콤마와 직접 연결");title.setTextColor(Color.WHITE);title.setTextSize(24);form.addView(title);
        TextView description=new TextView(this);description.setText("콤마와 같은 Wi-Fi·휴대폰 핫스팟에 연결하세요.\n캐롯웹에서 원래 경로와 v5 보정 제안을 함께 표시합니다.");
        description.setTextColor(0xffa9c2d4);description.setTextSize(14);description.setPadding(0,dp(12),0,dp(12));form.addView(description);
        address=new EditText(this);address.setTextColor(Color.WHITE);address.setHintTextColor(0xff849caf);address.setSingleLine(true);address.setInputType(17);
        address.setHint("콤마 IP · 예: 192.168.0.25");form.addView(address,new LinearLayout.LayoutParams(-1,dp(56)));
        LinearLayout actions=new LinearLayout(this);Button find=button("콤마 자동 찾기"),open=button("연결 · 경로 비교");
        find.setOnClickListener(v->discover());open.setOnClickListener(v->open(address.getText().toString()));
        actions.addView(find,new LinearLayout.LayoutParams(0,-2,1));actions.addView(open,new LinearLayout.LayoutParams(0,-2,1));form.addView(actions);
        message=new TextView(this);message.setTextColor(0xffa9c2d4);message.setPadding(0,dp(10),0,0);
        message.setText("주행 화면은 읽기 전용입니다. 차량의 제어 설정을 변경하지 않습니다.");form.addView(message);
        ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.addView(form);content.addView(scroll,new FrameLayout.LayoutParams(-1,-1));
    }
    private void stopScan(){epoch++;if(scan!=null)scan.cancel();scan=null;}
    private void discover(){
        stopScan();final int active=epoch;scan=new LanScanner.Cancellation();final LanScanner.Cancellation cancellation=scan;
        message.setText("같은 네트워크에서 콤마를 찾고 있습니다…");
        new Thread(()->{
            try{
                List<LanScanner.Route> routes=new ArrayList<>();for(AndroidLanRoutes.Entry entry:AndroidLanRoutes.collect(this))routes.add(entry.route);
                List<String> saved=new ArrayList<>();String previous=Address.origin(addressText());if(previous!=null)saved.add(previous);
                LanScanner.Result found=LanScanner.scan(LanScanner.plan(routes,saved),new ViewProbe(),cancellation,(done,total)->{},20000);
                runOnUiThread(()->{
                    if(isFinishing()||paused||epoch!=active||cancellation.stopped())return;scan=null;
                    if(found.found.isEmpty()){message.setText("콤마를 찾지 못했습니다. 현재 IP와 같은 Wi-Fi·핫스팟 연결을 확인하세요.");return;}
                    if(found.autoConnect()){open(found.found.get(0).origin());return;}
                    String[] choices=new String[found.found.size()];for(int i=0;i<choices.length;i++)choices[i]=found.found.get(i).origin();
                    new AlertDialog.Builder(this).setTitle("콤마 선택").setItems(choices,(d,index)->open(choices[index])).setNegativeButton("취소",null).show();
                });
            }catch(Exception failure){runOnUiThread(()->{if(epoch==active&&!paused)message.setText("자동 검색을 완료하지 못했습니다. 콤마 IP를 직접 입력할 수 있습니다.");});}
        },"comma-discovery").start();
    }
    private String addressText(){return getSharedPreferences("comma-v5",0).getString("origin","");}
    private void open(String entered){
        String target=Address.origin(entered);if(target==null){address.setError("콤마의 사설 IPv4 주소와 포트 7000을 입력하세요.");return;}
        stopScan();origin=target;AndroidLanRoutes.route(this,target);
        getSharedPreferences("comma-v5",0).edit().putString("origin",target).apply();
        address.setText(target);releasePage();page=new WebView(this);page.setBackgroundColor(NAVY);
        WebSettings settings=page.getSettings();settings.setJavaScriptEnabled(true);settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);settings.setAllowContentAccess(false);settings.setSupportMultipleWindows(false);settings.setJavaScriptCanOpenWindowsAutomatically(false);
        page.setWebChromeClient(new WebChromeClient());
        page.setWebViewClient(new WebViewClient(){
            @Override public boolean shouldOverrideUrlLoading(WebView v,WebResourceRequest r){return r.isForMainFrame()&&!r.getUrl().toString().startsWith(origin+"/turnlab/");}
            @Override public void onPageFinished(WebView v,String url){if(paused)v.evaluateJavascript("if(window.CarrotTurnLab)window.CarrotTurnLab.pause()",null);}
            @Override public void onReceivedError(WebView v,WebResourceRequest r,WebResourceError e){if(v==page&&r.isForMainFrame())failed("콤마에 연결할 수 없습니다. 현재 IP와 Wi-Fi 연결을 확인하세요.");}
            @Override public void onReceivedHttpError(WebView v,WebResourceRequest r,WebResourceResponse e){if(v==page&&r.isForMainFrame())failed("콤마의 carrot-wip-hybrid를 경로 비교 지원 버전으로 업데이트하세요.");}
        });
        content.addView(page,new FrameLayout.LayoutParams(-1,-1));showing=true;page.loadUrl(target+"/turnlab/");
    }
    private void failed(String text){showConnections();message.setText(text);}
    private void releasePage(){
        if(page==null)return;page.stopLoading();content.removeView(page);page.setWebChromeClient(null);page.setWebViewClient(null);page.destroy();page=null;
    }
    private void showConnections(){stopScan();showing=false;releasePage();AndroidLanRoutes.clearBinding(this);}
    @Override public void onBackPressed(){if(showing)showConnections();else super.onBackPressed();}
    @Override protected void onPause(){paused=true;stopScan();if(page!=null){page.evaluateJavascript("if(window.CarrotTurnLab)window.CarrotTurnLab.pause()",null);page.onPause();}super.onPause();}
    @Override protected void onResume(){super.onResume();paused=false;if(page!=null){AndroidLanRoutes.route(this,origin);page.onResume();page.evaluateJavascript("if(window.CarrotTurnLab)window.CarrotTurnLab.resume()",null);}}
    @Override protected void onStop(){AndroidLanRoutes.clearBinding(this);super.onStop();}
    @Override protected void onDestroy(){stopScan();releasePage();AndroidLanRoutes.clearBinding(this);super.onDestroy();}
}
