package kr.carrot.v5viewer;

import android.content.Context;
import android.net.*;
import java.net.*;
import java.util.*;

final class AndroidLanRoutes {
    // Never send Internet traffic through a process binding intended for the Comma WebView.
    static Network internet(Context app)throws java.io.IOException{
        ConnectivityManager cm=app.getSystemService(ConnectivityManager.class);
        Network active=cm.getActiveNetwork(),choice=null;
        for(Network n:cm.getAllNetworks()){
            NetworkCapabilities caps=cm.getNetworkCapabilities(n);
            if(caps==null||!caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)||
                !caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED))continue;
            if(n.equals(active))return n;
            if(choice==null)choice=n;
        }
        if(choice!=null)return choice;
        // Some networks block Android's connectivity probe. Keep the default route usable.
        if(active!=null)return active;
        throw new java.net.UnknownHostException("인터넷 연결이 없습니다.");
    }
    static final class Entry {
        final LanScanner.Route route;
        final Network network;
        Entry(LanScanner.Route route, Network network) { this.route = route; this.network = network; }
    }
    static List<Entry> collect(Context context) {
        LinkedHashMap<String, Entry> entries = new LinkedHashMap<>();
        Set<String> excludedInterfaces = new HashSet<>();
        Set<String> excludedAddresses = new HashSet<>();
        ConnectivityManager manager = (ConnectivityManager) context.getSystemService(Context.CONNECTIVITY_SERVICE);
        try {
            for (Network network : manager.getAllNetworks()) {
                NetworkCapabilities caps = manager.getNetworkCapabilities(network);
                LinkProperties links = manager.getLinkProperties(network);
                if (caps == null || links == null) continue;
                if (caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN) || caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR)) {
                    if (links.getInterfaceName() != null) excludedInterfaces.add(links.getInterfaceName().toLowerCase(Locale.US));
                    for (LinkAddress link : links.getLinkAddresses()) excludedAddresses.add(link.getAddress().getHostAddress());
                    continue;
                }
                if (!(caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) || caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET))) continue;
                for (LinkAddress link : links.getLinkAddresses()) {
                    if (!(link.getAddress() instanceof Inet4Address)) continue;
                    String ip = link.getAddress().getHostAddress();
                    try { entries.put(ip, new Entry(new LanScanner.Route(ip, link.getPrefixLength(), () -> network.getSocketFactory().createSocket()), network)); }
                    catch (IllegalArgumentException ignored) {}
                }
            }
        } catch (RuntimeException ignored) {}
        // A phone's hotspot downstream is not normally a ConnectivityManager Network.
        try {
            Enumeration<NetworkInterface> interfaces = NetworkInterface.getNetworkInterfaces();
            while (interfaces != null && interfaces.hasMoreElements()) {
                NetworkInterface iface = interfaces.nextElement();
                String name = iface.getName().toLowerCase(Locale.US);
                if (!iface.isUp() || iface.isLoopback() || iface.isPointToPoint() || excludedInterfaces.contains(name)
                    || !name.matches("(?:wlan|swlan|ap|softap|eth|en|rndis|usb|br[-_]).*")) continue;
                for (InterfaceAddress link : iface.getInterfaceAddresses()) {
                    InetAddress local = link.getAddress();
                    if (!(local instanceof Inet4Address) || entries.containsKey(local.getHostAddress()) || excludedAddresses.contains(local.getHostAddress())) continue;
                    try {
                        LanScanner.Route route = new LanScanner.Route(local.getHostAddress(), link.getNetworkPrefixLength(), () -> {
                            Socket socket = new Socket();
                            try { socket.bind(new InetSocketAddress(local, 0)); return socket; }
                            catch (java.io.IOException error) { socket.close(); throw error; }
                        });
                        entries.put(local.getHostAddress(), new Entry(route, null));
                    } catch (IllegalArgumentException ignored) {}
                }
            }
        } catch (Exception ignored) {}
        return new ArrayList<>(entries.values());
    }
    static void route(Context context, String origin) {
        if (origin == null) return;
        Network selected = null;
        try {
            long ip = LanScanner.ipv4(new URI(origin).getHost());
            for (Entry entry : collect(context)) if (entry.route.contains(ip)) { selected = entry.network; break; }
            ConnectivityManager manager = (ConnectivityManager) context.getSystemService(Context.CONNECTIVITY_SERVICE);
            // WebView also needs the local Wi-Fi route when mobile data is the default network.
            manager.bindProcessToNetwork(selected);
        } catch (Exception ignored) {}
    }
    static void clearBinding(Context context) {
        try {
            ((ConnectivityManager) context.getSystemService(Context.CONNECTIVITY_SERVICE)).bindProcessToNetwork(null);
        } catch (RuntimeException ignored) {}
    }
}
