package kr.carrot.v5viewer;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;

/** Bounded IPv4 discovery. Only addresses on a supplied private LAN are probed. */
public final class LanScanner {
    public interface Sockets { Socket create() throws IOException; }
    public interface Probe { boolean matches(Target target, Cancellation cancellation) throws Exception; }
    public interface Progress { void update(int finished, int total); }
    public static final class Route {
        public final long local;
        public final int prefix;
        public final Sockets sockets;
        public Route(String local, int prefix, Sockets sockets) {
            this.local = ipv4(local);
            if (!isPrivate(this.local) || prefix < 1 || prefix > 30) throw new IllegalArgumentException("LAN route");
            this.prefix = prefix;
            this.sockets = sockets;
        }
        long mask() { return (0xffffffffL << (32 - prefix)) & 0xffffffffL; }
        boolean contains(long ip) { return isPrivate(ip) && (ip & mask()) == (local & mask()); }
        boolean host(long ip) {
            long first = local & mask(), last = first | (~mask() & 0xffffffffL);
            return contains(ip) && ip != local && ip != first && ip != last;
        }
    }
    public static final class Target {
        public final Route route;
        public final String address;
        public final int port;
        Target(Route route, long address, int port) { this.route = route; this.address = dotted(address); this.port = port; }
        public String origin() { return "http://" + address + ":" + port; }
        public InetSocketAddress socketAddress() { return new InetSocketAddress(address, port); }
        public Socket newSocket() throws IOException { return route == null ? new Socket() : route.sockets.create(); }
    }
    public static final class Plan {
        public final List<Target> targets;
        public final boolean partial;
        Plan(List<Target> targets, boolean partial) { this.targets = Collections.unmodifiableList(targets); this.partial = partial; }
    }
    public static final class Result {
        public final List<Target> found;
        public final boolean complete;
        Result(List<Target> found, boolean complete) { this.found = Collections.unmodifiableList(found); this.complete = complete; }
        public boolean autoConnect() { return complete && found.size() == 1; }
    }
    public static final class Cancellation {
        private final AtomicBoolean stopped = new AtomicBoolean();
        private final Set<Socket> open = new LinkedHashSet<>();
        public boolean stopped() { return stopped.get() || Thread.currentThread().isInterrupted(); }
        public synchronized boolean add(Socket socket) {
            if (stopped()) { close(socket); return false; }
            open.add(socket); return true;
        }
        public synchronized void remove(Socket socket) { open.remove(socket); close(socket); }
        public synchronized void cancel() {
            stopped.set(true);
            for (Socket socket : open) close(socket);
            open.clear();
        }
        private static void close(Socket socket) { try { socket.close(); } catch (IOException ignored) {} }
    }

    public static Plan plan(List<Route> routes, List<String> preferred) {
        LinkedHashMap<String, Target> targets = new LinkedHashMap<>();
        boolean partial = routes.size() > 4;
        List<Route> bounded = routes.subList(0, Math.min(4, routes.size()));
        // Preserve typed/saved ports, but never scan a saved address on a different network.
        for (String value : preferred) {
            if (value == null || value.trim().isEmpty()) continue;
            try {
                String text = value.trim();
                java.net.URI uri = new java.net.URI(text.contains("://") ? text : "http://" + text);
                if (!"http".equals(uri.getScheme()) || uri.getUserInfo() != null || uri.getQuery() != null || uri.getFragment() != null) continue;
                if (uri.getPath() != null && !uri.getPath().isEmpty() && !"/".equals(uri.getPath())) continue;
                long ip = ipv4(uri.getHost()); int port = uri.getPort() < 0 ? 7000 : uri.getPort();
                if (port < 1 || port > 65535) continue;
                for (Route route : bounded) if (route.host(ip)) add(targets, route, ip, port);
            } catch (Exception ignored) {}
        }
        for (Route route : bounded) {
            // At most 1,022 hosts per interface. On huge LANs inspect the local /24.
            int scanPrefix = route.prefix < 22 ? 24 : route.prefix;
            partial |= scanPrefix != route.prefix;
            long mask = (0xffffffffL << (32 - scanPrefix)) & 0xffffffffL;
            long first = route.local & mask, last = first | (~mask & 0xffffffffL);
            for (long ip = first; ip <= last; ip++) if (route.host(ip)) add(targets, route, ip, 7000);
        }
        return new Plan(new ArrayList<>(targets.values()), partial);
    }

    /** Retry only user-saved private destinations before sweeping the LAN.
     * Some Android hotspot interfaces are hidden from enumeration; an explicit
     * saved address can still be reachable through the system routing table. */
    public static Target findPreferred(List<Route> routes, List<String> preferred, Probe probe, Cancellation cancellation) {
        Set<String> tried = new LinkedHashSet<>();
        for (String value : preferred) {
            if (cancellation.stopped() || tried.size() >= 3) return null;
            if (value == null || value.trim().isEmpty()) continue;
            try {
                String text = value.trim();
                java.net.URI uri = new java.net.URI(text.contains("://") ? text : "http://" + text);
                if (!"http".equals(uri.getScheme()) || uri.getUserInfo() != null || uri.getQuery() != null || uri.getFragment() != null) continue;
                if (uri.getPath() != null && !uri.getPath().isEmpty() && !"/".equals(uri.getPath())) continue;
                long ip = ipv4(uri.getHost());
                int port = uri.getPort() < 0 ? 7000 : uri.getPort();
                if (!isPrivate(ip) || port < 1 || port > 65535) continue;
                Target target = new Target(null, ip, port);
                if (!tried.add(target.origin())) continue;
                boolean matchedRoute = false;
                for (Route route : routes) if (route.host(ip)) {
                    matchedRoute = true;
                    target = new Target(route, ip, port);
                    if (!cancellation.stopped() && probe.matches(target, cancellation)) return target;
                }
                if (!matchedRoute && !cancellation.stopped() && probe.matches(target, cancellation)) return target;
            } catch (Exception ignored) {}
        }
        return null;
    }
    private static void add(LinkedHashMap<String, Target> targets, Route route, long ip, int port) {
        Target target = new Target(route, ip, port);
        // The same destination can be reachable on distinct bound Android networks.
        String key = route.local + "/" + route.prefix + "/" + target.origin();
        if (!targets.containsKey(key)) targets.put(key, target);
    }
    public static Result scan(Plan plan, Probe probe, Cancellation cancellation, Progress progress, long budgetMillis) {
        ExecutorService pool = Executors.newFixedThreadPool(32, runnable -> {
            Thread thread = new Thread(runnable, "comma-lan-probe"); thread.setDaemon(true); return thread;
        });
        CompletionService<Target> completed = new ExecutorCompletionService<>(pool);
        LinkedHashMap<String, Target> found = new LinkedHashMap<>();
        int finished = 0;
        long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(budgetMillis);
        try {
            for (Target target : plan.targets) {
                if (cancellation.stopped()) break;
                completed.submit(() -> !cancellation.stopped() && probe.matches(target, cancellation) ? target : null);
            }
            while (finished < plan.targets.size() && !cancellation.stopped() && System.nanoTime() < deadline) {
                Future<Target> future = completed.poll(100, TimeUnit.MILLISECONDS);
                if (future == null) continue;
                finished++;
                try { Target target = future.get(); if (target != null) found.put(target.origin(), target); }
                catch (ExecutionException ignored) {}
                progress.update(finished, plan.targets.size());
            }
            boolean complete = finished == plan.targets.size() && !cancellation.stopped() && !plan.partial;
            return new Result(new ArrayList<>(found.values()), complete);
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            return new Result(new ArrayList<>(found.values()), false);
        } finally {
            cancellation.cancel();
            pool.shutdownNow();
        }
    }
    public static long ipv4(String text) {
        if (text == null) return -1;
        String[] parts = text.split("\\.", -1);
        if (parts.length != 4) return -1;
        long value = 0;
        for (String part : parts) {
            if (!part.matches("0|[1-9][0-9]{0,2}")) return -1;
            int n = Integer.parseInt(part); if (n > 255) return -1;
            value = (value << 8) | n;
        }
        return value;
    }
    public static boolean isPrivate(long ip) {
        return ip >= 0 && ((ip >>> 24) == 10 || (ip >>> 20) == 0xac1 || (ip >>> 16) == 0xc0a8);
    }
    public static String dotted(long ip) { return (ip >>> 24) + "." + ((ip >>> 16) & 255) + "." + ((ip >>> 8) & 255) + "." + (ip & 255); }
}
