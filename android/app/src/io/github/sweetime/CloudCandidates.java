package io.github.sweetime;

import android.os.SystemClock;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashSet;

/** Lookups explicitly submitted from the keyboard. Results use U+001E separators. */
enum CloudCandidates {
    GOOGLE("Google", "https://www.google.com/transliterate?langpair=ja-Hira%7Cja&text="),
    SIMEJI("Simeji", "https://cloud.simeji.me/py?ol=1&switch=2&section=0&ver=10.7&api_version=2&web=1&py=");

    private final String provider;
    private final String endpoint;
    private static final int TIMEOUT_MS = 3000;
    private static final int MAX_RESPONSE_BYTES = 1024 * 1024;
    private static final int MAX_CANDIDATES = 12;

    CloudCandidates(String provider, String endpoint) {
        this.provider = provider;
        this.endpoint = endpoint;
    }

    String lookup(String reading) throws IOException, JSONException {
        if (Thread.currentThread().isInterrupted()) throw new IOException("Lookup cancelled");
        // The trailing comma keeps Google from splitting the reading.
        String query = this == GOOGLE ? reading + "," : reading;
        URL url = new URL(endpoint + URLEncoder.encode(query, StandardCharsets.UTF_8.name()));
        HttpURLConnection connection = (HttpURLConnection) url.openConnection();
        connection.setConnectTimeout(TIMEOUT_MS);
        connection.setReadTimeout(TIMEOUT_MS);
        connection.setInstanceFollowRedirects(false);
        connection.setUseCaches(false);
        if (this == SIMEJI) connection.setRequestProperty("Accept", "application/json");
        long deadline = SystemClock.elapsedRealtime() + TIMEOUT_MS * 2L;
        try {
            if (connection.getResponseCode() != HttpURLConnection.HTTP_OK) {
                throw new IOException(provider + " request failed");
            }
            try (InputStream in = connection.getInputStream()) {
                ByteArrayOutputStream body = new ByteArrayOutputStream();
                byte[] buffer = new byte[4096];
                for (int n; (n = in.read(buffer)) != -1; ) {
                    if (body.size() + n > MAX_RESPONSE_BYTES
                            || SystemClock.elapsedRealtime() >= deadline
                            || Thread.currentThread().isInterrupted()) {
                        throw new IOException(provider + " response limit exceeded");
                    }
                    body.write(buffer, 0, n);
                }
                String response = body.toString(StandardCharsets.UTF_8.name());
                return this == GOOGLE ? parseGoogle(reading, response) : parseSimeji(reading, response);
            }
        } finally {
            connection.disconnect();
        }
    }

    /** The candidates of a response with exactly the one segment asked for. */
    private static String parseGoogle(String reading, String response) throws JSONException {
        JSONArray segments = new JSONArray(response);
        LinkedHashSet<String> words = new LinkedHashSet<>();
        if (segments.length() != 1) return "";
        JSONArray segment = segments.optJSONArray(0);
        if (segment == null || !reading.equals(segment.optString(0))) return "";
        JSONArray candidates = segment.optJSONArray(1);
        for (int i = 0; candidates != null && i < candidates.length()
                && words.size() < MAX_CANDIDATES; i++) {
            addWord(words, candidates.opt(i));
        }
        return String.join("\u001e", words);
    }

    private static String parseSimeji(String reading, String response) throws JSONException {
        JSONArray data = new JSONObject(response).optJSONArray("data");
        LinkedHashSet<String> words = new LinkedHashSet<>();
        for (int i = 0; data != null && i < data.length() && words.size() < MAX_CANDIDATES; i++) {
            JSONObject group = data.optJSONObject(i);
            if (group == null || !reading.equals(group.optString("hira"))) continue;
            JSONArray candidates = group.optJSONArray("candidates");
            for (int j = 0; candidates != null && j < candidates.length()
                    && words.size() < MAX_CANDIDATES; j++) {
                JSONObject candidate = candidates.optJSONObject(j);
                if (candidate == null) continue;
                int type = candidate.optInt("type");
                if (type == 9 || type == 10) addWord(words, candidate.opt("word"));
            }
        }
        return String.join("\u001e", words);
    }

    private static void addWord(LinkedHashSet<String> words, Object value) {
        if (!(value instanceof String)) return;
        String word = (String) value;
        if (!word.trim().isEmpty() && word.length() <= 160
                && word.codePoints().noneMatch(Character::isISOControl)) {
            words.add(word);
        }
    }
}
