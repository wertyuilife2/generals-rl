// A short simultaneous-move search. Either player may delay, move onto
// a rival source, or reinforce a contested tile. The chosen order has to
// work against every generated reply, without seeing which one was picked.
// A cutoff discards the whole incomplete iteration.
Move contactSearch(Move prior, int king, const Grid<int> &dist) {
    constexpr int contactDepth = 4;
    int holder = tile[king].side;
    bool defend = holder == me;
    // A defender one square outside the attack radius can hit the
    // origin immediately. A Manhattan disk of radius five has 61 cells.
    constexpr int radius = contactDepth + 1;
    constexpr int cells = 1 + 2 * radius * (radius + 1);
    std::array<int, cells> area{}, farms{};
    int size = 0, farmCount = 0;
    around(king, radius, [&](int c) {
        if (dist[c] > radius || !open(c))
            return;
        local[c] = {tile[c].side, defense[c]};
        area[size++] = c;
        if (tile[c].kind)
            farms[farmCount++] = c;
    });
    if (valid(prior)) {
        for (int c : {prior.a, prior.b})
            local[c] = {tile[c].side, defense[c]};
    } else
        prior = {};
    struct Choices {
        std::array<Move, 16> orders{};
        int count = 0;
        void add(Move m) {
            if (count == int(orders.size()))
                return;
            for (int i = 0; i < count; ++i)
                if (sameOrder(m, orders[i]))
                    return;
            orders[count++] = m;
        }
    };
    int budget = 1550;
    Move answer = prior;
    auto solve = [&](auto &&self, int ply, int left) -> bool {
        Choices blue, red;
        if (!ply)
            blue.add(prior);
        auto &attack = defend ? red : blue;
        auto &guard = defend ? blue : red;
        bool threatNow = false;
        for (int i = 0; i < size; ++i) {
            int c = area[i];
            if (dist[c] > left || side(c) < 0 || strength(c) <= 1 || side(c) == holder)
                continue;
            for (int v : adj[c]) {
                if (!open(v) || dist[v] >= left)
                    continue;
                if (v == king && strength(c) <= strength(king) + 1 && left == 1 &&
                    !(defend && !ply && prior.a == king))
                    continue;
                attack.add({c, v});
                threatNow = true;
            }
        }
        // The incumbent order may itself expose the general. Keep testing
        // marginal hits until it is known that the guard stays put.
        if (!threatNow)
            return defend;
        guard.add({});
        attack.add({});
        for (int i = 0; i < size; ++i) {
            int c = area[i];
            if (dist[c] > left + 1 || side(c) != holder || strength(c) <= 1)
                continue;
            for (int v : adj[c]) {
                if (!open(v) || dist[v] > left)
                    continue;
                bool strike = side(v) == 1 - holder && strength(v) > 1;
                if (strike || (c != king && dist[v] < dist[c] && dist[v] < left))
                    guard.add({c, v});
            }
        }
        // A delayed or unsupported attack has no value at the horizon.
        for (int i = 0; i < blue.count; ++i) {
            Move a = blue.orders[i];
            bool wins = true;
            for (int j = 0; j < red.count && wins; ++j) {
                Move b = red.orders[j];
                if (--budget < 0)
                    return false;
                int x = a.a < 0 ? king : a.a, y = a.a < 0 ? king : a.b;
                int u = b.a < 0 ? king : b.a, v = b.a < 0 ? king : b.b;
                auto X = local[x], Y = local[y], U = local[u], V = local[v];
                if (first(a, b, ply)) {
                    apply(a, me);
                    apply(b, 1 - me);
                } else {
                    apply(b, 1 - me);
                    apply(a, me);
                }
                if (side(king) != holder)
                    wins = !defend;
                else if (left == 1)
                    wins = defend;
                else {
                    int next = t + ply + 1;
                    auto production = [&](int delta) {
                        if (next % 2 == 0)
                            for (int j1 = 0; j1 < farmCount; ++j1)
                                if (side(farms[j1]) >= 0)
                                    local[farms[j1]].force += delta;
                        if (next % 50 == 0)
                            for (int j1 = 0; j1 < size; ++j1)
                                if (side(area[j1]) >= 0)
                                    local[area[j1]].force += delta;
                    };
                    production(1);
                    wins = self(self, ply + 1, left - 1);
                    production(-1);
                }
                local[x] = X;
                local[y] = Y;
                local[u] = U;
                local[v] = V;
                if (budget < 0)
                    return false;
            }
            if (wins) {
                if (!ply)
                    answer = a;
                return true;
            }
        }
        return false;
    };
    // First protect against the shortest threats. Do not lose that move
    // because some longer branch could not be completed.
    Move complete = prior;
    for (int turns = 2; turns <= contactDepth; ++turns) {
        prior = complete;
        if (solve(solve, 0, turns) && budget >= 0) {
            complete = answer;
            if (!defend)
                break;
        }
        if (budget < 0)
            break;
    }
    return complete;
}

Move contact(Move prior) {
    if (players != 2 || t < 50 ||
        (valid(prior) && hostile(prior.b) && tile[prior.b].kind == 2 && pop(prior.a) > pop(prior.b) + 1))
        return prior;
    for (int e : them)
        if (tile[e].seen == t && base[e] <= 4 && pop(e) >= 3 &&
            (pop(e) >= pop(home) || prior.a == home || threat[home] > 0))
            return contactSearch(prior, home, base);
    if (kings.empty() || focus < 0 || tile[focus].seen != t || tile[focus].kind != 2 || !hostile(focus) ||
        fromGoal[focus] != 0 || frontRunner.deficit > 0 || (danger >= 0 && base[danger] <= 9))
        return prior;
    for (int u : units)
        if (fromGoal[u] <= 4 && pop(u) >= pop(focus) + fromGoal[u])
            return contactSearch(prior, focus, fromGoal);
    return prior;
}
