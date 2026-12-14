// Check a proposed schedule against the observed board and production
// clock. Enemy interference is assessed separately by the joint rollout.
bool replayOrders(const Move *line, int count) {
    for (int c = 0; c < n; ++c)
        local[c] = {tile[c].side, defense[c]};
    for (int i = 0; i < count; ++i) {
        Move m = line[i];
        if (side(m.a) != me || strength(m.a) < 2)
            return false;
        apply(m, me);
        if (side(m.b) != me)
            return false;
        if ((t + i + 1) % 2 == 0) {
            ++local[home].force;
            for (int c : kings)
                ++local[c].force;
            for (int c : producers)
                if (side(c) >= 0)
                    ++local[c].force;
        }
        if ((t + i + 1) % 50 == 0)
            for (int c = 0; c < n; ++c)
                if (side(c) >= 0)
                    ++local[c].force;
    }
    return true;
}
