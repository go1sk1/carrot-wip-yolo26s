package kr.carrot.v5viewer;
import java.net.URI;

final class Address {
    static String origin(String text) {
        try {
            String value=text.trim();if(!value.contains("://"))value="http://"+value;
            URI uri=URI.create(value);
            if(!"http".equals(uri.getScheme())||uri.getRawUserInfo()!=null||uri.getRawQuery()!=null||uri.getRawFragment()!=null||
                !(uri.getRawPath().isEmpty()||"/".equals(uri.getRawPath()))||!(uri.getPort()==-1||uri.getPort()==7000))return null;
            long ip=LanScanner.ipv4(uri.getHost());
            return LanScanner.isPrivate(ip)?"http://"+LanScanner.dotted(ip)+":7000":null;
        }catch(RuntimeException invalid){return null;}
    }
}
