// Offline C++17 port in progress of Human.exe (EklipZ). See LICENSE.txt.
#include "opening.h"
#include "endgame.h"
#include "strategy.h"
#include <memory>

namespace human {
class Game {
  public:
    Board board;

  private:
    SpawnMap spawns;
    Tracker tracker;
    Opening opening;
    Defense defense;
    Attack attack;
    Strategy strategy;
    ForwardRoute forward;
    Move decide(const ArenaObservation &obs) {
        spawns.advance(Work{768});
        if (!spawns.ready())
            return {};
        spawns.observeOpening();
        tracker.update(obs);
        if (board.tick >= cycle || (board.tick > 0 && board.owned.size() > 1 && firstTurn))
            opening.finished = true;
        firstTurn = false;
        if (!opening.finished && board.hostiles.empty()) {
            Move m = opening.next(spawns, Work{750000});
            if (m || !opening.finished)
                return m;
        }
        defense.update(Work{128});
        if (auto move = attack.kill(defense, Work{2048}))
            return move;
        if (tracker.threat[board.home] > 0) {
            auto clear = defense.clearVision();
            if (clear && board.homeDist[clear.to] == 1 && board.cells[clear.to].army > 2)
                return clear;
        }
        if (auto move = defense.respond(Work{256}))
            return move;
        if (auto move = defense.clearVision())
            return move;
        if (auto move = forward.next(defense.strategicReserve()))
            return move;
        if (auto move = defense.buildReserve(Work{128}))
            return move;
        if (!opening.finished) {
            Move m = opening.next(spawns, Work{750000});
            if (m || !opening.finished)
                return m;
        }
        return strategy.next(defense.strategicReserve(), Work{512});
    }
    bool firstTurn = true;

  public:
    explicit Game(int me, uint64_t seed)
        : board(me, seed), spawns(board), tracker(board, spawns), opening(board,tracker), defense(board, tracker),
          attack(board, tracker), strategy(board, tracker, spawns), forward(board, tracker) {}
    int64_t play(const ArenaObservation &obs) {
        board.update(obs);
        if (board.live < 2)
            return 0;
        if (!board.tick) {
            spawns.advance(Work{256});
            return 0;
        }
        return board.encode(decide(obs));
    }
};

struct Controller {
    int seat;
    uint64_t seed;
    std::unique_ptr<Game> game;
    int64_t step(const ArenaObservation &obs) {
        if (obs.player != seat || seat < 0 || seat >= obs.players || obs.players > maxPlayers ||
            obs.width < 1 || obs.height < 1 || obs.width > 64 || obs.height > 64 || obs.general_pos < 0 ||
            obs.general_pos >= obs.width * obs.height || !obs.alive || !obs.alive[seat] || !obs.terrain ||
            !obs.structure || !obs.visible || !obs.owner || !obs.army || !obs.total_army || !obs.total_land ||
            !obs.total_cities || !obs.fog_obstacles)
            return 0;
        if (!game || obs.tick <= game->board.tick || game->board.w != obs.width ||
            game->board.h != obs.height || game->board.players != obs.players ||
            game->board.home != obs.general_pos)
            game = std::make_unique<Game>(seat, seed);
        return game->play(obs);
    }
};
} // namespace human

extern "C" void *arena_create(int player, uint64_t seed, const char *) {
    return new human::Controller{player, seed, {}};
}
extern "C" int64_t arena_act(void *instance, const ArenaObservation *obs) {
    return instance && obs ? static_cast<human::Controller *>(instance)->step(*obs) : 0;
}
extern "C" void arena_destroy(void *instance) {
    delete static_cast<human::Controller *>(instance);
}
