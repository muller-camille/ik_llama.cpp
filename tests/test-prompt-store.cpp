// The files of the prompt cache that the server keeps in a directory (--cache-ram-dir,
// examples/server/server-prompt-store.h): what is written is what is read back, by the same process and by one
// that starts later; one store at a time has the directory; the files of another model are left alone and no
// file is ever replaced; a file that was not finished, or cannot be written for lack of room, leaves nothing
// behind. No model is needed: the state is random bytes here.

#include "../examples/server/server-prompt-store.h"

#include <cstddef>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#if SERVER_PROMPT_STORE_POSIX

#include <csignal>
#include <sys/resource.h>

static int n_fail = 0, n_checks = 0;

static void check(bool ok, const char * what) {
    ++n_checks;
    if (!ok) ++n_fail;
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

static std::mt19937 rng(34);

static std::vector<uint8_t> bytes(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto & b : v) b = (uint8_t)rng();
    return v;
}

struct conversation {
    std::string meta;
    std::vector<uint8_t> state;
    std::vector<server_prompt_store::ckpt_out> ckpts;
    server_prompt_store::entry entry;
};

static conversation make(size_t state_size, int n_ckpt) {
    conversation c;
    c.meta = "{\"tokens\":[" + std::to_string(rng()) + "],\"n\":" + std::to_string(state_size) + "}";
    c.state = bytes(state_size);
    for (int i = 0; i < n_ckpt; ++i) {
        server_prompt_store::ckpt_out k;
        k.pos_min = (int32_t)(rng()%1000); k.pos_max = k.pos_min + (int32_t)(rng()%100000);
        k.n_tokens = (int64_t)rng()*7; k.prompt_end = i == n_ckpt - 2; k.lcp_root = i == 1;
        const std::vector<uint8_t> b = bytes(i == 1 ? 0 : i == 3 ? ((size_t) 5 << 20) + rng()%5000 : 1 + rng()%70000);
        k.data = server_bytes(b.begin(), b.end());
        c.ckpts.push_back(std::move(k));
    }
    return c;
}

static bool write(server_prompt_store & store, conversation & c, bool fill_ok = true) {
    std::vector<server_prompt_store::ckpt_in> in;
    for (const auto & k : c.ckpts) in.push_back({ k.pos_min, k.pos_max, k.n_tokens, k.prompt_end, k.data.data(), k.data.size(), k.lcp_root });
    return store.write(c.meta, c.state.size(), [&] (uint8_t * dst) {
        if (fill_ok) memcpy(dst, c.state.data(), c.state.size());
        return fill_ok;
    }, in, c.entry);
}

static bool same_bytes(const server_ckpt_bytes & a, const server_ckpt_bytes & b) {
    return a.size() == b.size() && a.empty() == (a.size() == 0) && (a.empty() || memcmp(a.data(), b.data(), a.size()) == 0);
}

// what the store gives for an entry is what the conversation was made of
static bool same(server_prompt_store & store, const server_prompt_store::entry & e, const conversation & c) {
    if (e.meta != c.meta || e.state_size != c.state.size() || e.n_ckpt != c.ckpts.size()) return false;
    if (e.state_size > 0) {
        const uint8_t * p = store.map_state(e);
        const bool ok = p && memcmp(p, c.state.data(), c.state.size()) == 0;
        store.unmap_state(e, p);
        if (!ok) return false;
    }
    std::vector<server_prompt_store::ckpt_out> got;
    if (!store.read_checkpoints(e, got) || got.size() != c.ckpts.size()) return false;
    size_t total = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const auto & a = got[i]; const auto & b = c.ckpts[i];
        if (a.pos_min != b.pos_min || a.pos_max != b.pos_max || a.n_tokens != b.n_tokens || a.prompt_end != b.prompt_end || a.lcp_root != b.lcp_root || !same_bytes(a.data, b.data) ||
            a.data.in_file() != (store.ckpt_in_file && e.ckpt_size > 0)) return false;
        total += a.data.size();
    }
    return total == e.ckpt_size;
}

static std::vector<uint8_t> whole_file(const std::string & path) {
    std::vector<uint8_t> res;
    if (FILE * f = fopen(path.c_str(), "rb")) {
        uint8_t buf[65536];
        for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) res.insert(res.end(), buf, buf + n);
        fclose(f);
    }
    return res;
}

static size_t count_files(const std::string & dir) {
    size_t n = 0;
    if (DIR * d = opendir(dir.c_str())) {
        while (const dirent * de = readdir(d)) n += de->d_name[0] != '.';
        closedir(d);
    }
    return n;
}

int main() {
    const char * tmp = getenv("TMPDIR");
    std::string base = std::string(tmp && tmp[0] ? tmp : "/tmp") + "/test-prompt-store-XXXXXX";
    if (!mkdtemp(&base[0])) { printf("cannot make a directory in %s\n", tmp && tmp[0] ? tmp : "/tmp"); return 1; }
    const std::string dir = base + "/a/cache";
    const uint64_t model = server_prompt_store::hash("model A|1234|5120");
    const uint64_t model_b = server_prompt_store::hash("model B|1234|5120");
    struct stat st;
    bool ok;

    // conversations of several sizes: a state of one byte, one that ends on a page, large ones, no checkpoint or several
    std::vector<conversation> all;
    all.push_back(make(1, 0));
    all.push_back(make(4096, 1));
    all.push_back(make(5000, 3));
    all.push_back(make((size_t)3 << 20, 5));
    all.push_back(make(((size_t)1 << 20) + 17, 32));
    {
        server_prompt_store store;
        check(store.open(dir + "/", model), "the directory is made, with the ones above it");
        check(stat(dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700, "it is for its owner only");
        ok = true;
        for (auto & c : all) ok = write(store, c) && ok;
        check(ok, "five conversations are written");
        check(count_files(dir) == all.size(), "one file each, and nothing else to see in the directory");
        ok = true;
        for (auto & c : all) ok = same(store, c.entry, c) && ok;
        check(ok, "each one reads back as it was written");
        ok = true;
        for (auto & c : all) ok = stat(c.entry.path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600 && ok;
        check(ok, "the files are for their owner only");

        // several threads, or checkpoints that are copied into memory: the same files and the same bytes
        for (const int n_threads : { 2, 7, 16 }) for (const bool in_file : { true, false }) {
            store.n_threads    = n_threads;
            store.ckpt_in_file = in_file;
            ok = true;
            for (auto & c : all) {
                conversation again = make(0, 0);
                again.meta = c.meta; again.state = c.state;
                for (const auto & k : c.ckpts) again.ckpts.push_back(k);
                ok = write(store, again) && same(store, again.entry, c) && ok;
                std::vector<uint8_t> a = whole_file(c.entry.path), b = whole_file(again.entry.path);
                ok = ok && a.size() == b.size() && a.size() > 24 && memcmp(a.data() + 24, b.data() + 24, a.size() - 24) == 0; // but for its number
                store.remove(again.entry);
            }
            check(ok, in_file ? "several threads write the same file, and the checkpoints are read in it" : "the same with the checkpoints copied into memory");
        }
        store.ckpt_in_file = true;
        {
            // checkpoints that lie in a file outlive it, go from hand to hand, and are written to the next one
            conversation c = make(100000, 6);
            std::vector<server_prompt_store::ckpt_out> got;
            ok = write(store, c) && store.read_checkpoints(c.entry, got) && got.size() == 6;
            store.remove(c.entry);
            check(ok && access(c.entry.path.c_str(), F_OK) != 0, "a conversation is taken back and its file removed");
            for (size_t i = 0; ok && i < got.size(); ++i) ok = got[i].data.in_file() && same_bytes(got[i].data, c.ckpts[i].data);
            check(ok, "its checkpoints are still there");
            server_ckpt_bytes one = got[3].data, other = std::move(got[3].data);
            ok = got[3].data.empty() && !got[3].data.in_file() && same_bytes(one, c.ckpts[3].data) && same_bytes(other, one);
            ok = ok && other.take().empty() && other.empty() && !other.in_file();
            check(ok, "one is copied, moved and given up, and what it was moved from is empty");
            got[3].data = one;
            conversation next = make(0, 0);
            next.meta = c.meta; next.state = c.state; next.ckpts = got;
            ok = write(store, next) && same(store, next.entry, c);
            got.clear(); next.ckpts.clear(); one = server_ckpt_bytes();
            check(ok && same(store, next.entry, c), "they are written to another file from there, and read in it");
            store.remove(next.entry);
            // a file whose last checkpoint says that it is larger than the file: none of them is given
            for (const bool in_file : { true, false }) {
                store.ckpt_in_file = in_file;
                conversation bad = make(5000, 3);
                ok = write(store, bad) && same(store, bad.entry, bad);
                const uint64_t last = bad.entry.state_off + bad.entry.state_size + bad.entry.n_ckpt*sizeof(server_prompt_store::ckpt_record) +
                    bad.entry.ckpt_size - bad.ckpts.back().data.size() - sizeof(server_prompt_store::ckpt_record);
                const uint64_t size = bad.ckpts.back().data.size() + 5;
                FILE * f = fopen(bad.entry.path.c_str(), "r+b");
                ok = ok && f && fseek(f, (long) (last + offsetof(server_prompt_store::ckpt_record, size)), SEEK_SET) == 0 && fwrite(&size, sizeof(size), 1, f) == 1;
                if (f) fclose(f);
                check(ok && !store.read_checkpoints(bad.entry, got) && got.empty() && !store.error.empty(),
                    in_file ? "a checkpoint larger than what is left of its file is refused" : "the same where they are copied into memory");
                store.remove(bad.entry);
            }
            store.ckpt_in_file = true;
            // the memory of one that is in memory goes to another
            server_ckpt_bytes owned = server_bytes(1000, 7);
            const uint8_t * p = owned.data();
            const server_bytes spare = owned.take();
            check(spare.size() == 1000 && spare.data() == p && owned.empty(), "the memory of a checkpoint can be used again");
        }

        // one server at a time
        server_prompt_store second;
        check(!second.open(dir, model) && !second.error.empty(), "a second store cannot open the directory while the first one has it");
        printf("     (the reason given: %s)\n", second.error.c_str());
    }

    // a process that starts later
    {
        server_prompt_store later;
        size_t n_other = 9, n_bad = 9;
        ok = later.open(dir, model);
        auto found = later.scan(n_other, n_bad);
        ok = ok && found.size() == all.size() && n_other == 0 && n_bad == 0;
        for (size_t i = 0; ok && i < found.size(); ++i) ok = found[i].seq == all[i].entry.seq && same(later, found[i], all[i]);
        check(ok, "a store opened once the first one is closed finds them, the oldest first, and reads the same bytes");

        // a file that sits where the next one would go is not replaced
        char name[80];
        snprintf(name, sizeof(name), "/p-%016llx-%016llx.ikpc", (unsigned long long)model, (unsigned long long)later.next_seq);
        const std::string taken = dir + name;
        FILE * f = fopen(taken.c_str(), "wb"); fputs("someone else's", f); fclose(f);
        conversation c = make(777, 2);
        ok = write(later, c) && c.entry.seq > all.back().entry.seq && c.entry.path != taken && same(later, c.entry, c);
        char buf[32] = { 0 };
        f = fopen(taken.c_str(), "rb"); const size_t n = fread(buf, 1, sizeof(buf) - 1, f); fclose(f);
        check(ok && n == 14 && strcmp(buf, "someone else's") == 0, "what it writes then is newer than what it found, and takes the place of no file");
        unlink(taken.c_str());
        later.remove(c.entry);
        check(count_files(dir) == all.size(), "a conversation that is removed takes its file with it");
    }

    // another model in the same directory
    {
        server_prompt_store other;
        size_t n_other = 0, n_bad = 0;
        ok = other.open(dir, model_b);
        auto found = other.scan(n_other, n_bad);
        check(ok && found.empty() && n_other == all.size() && n_bad == 0 && count_files(dir) == all.size(),
              "another model finds none of them and leaves the files");
        conversation c = make(3000, 1);
        ok = write(other, c) && same(other, c.entry, c) && count_files(dir) == all.size() + 1;
        for (auto & a : all) ok = ok && c.entry.path != a.entry.path;
        check(ok, "what the other model writes goes to a file of its own");
        other.remove(c.entry);
    }
    {
        server_prompt_store again;
        size_t n_other = 0, n_bad = 0;
        ok = again.open(dir, model);
        auto found = again.scan(n_other, n_bad);
        ok = ok && found.size() == all.size();
        for (size_t i = 0; ok && i < found.size(); ++i) ok = same(again, found[i], all[i]);
        check(ok, "and the conversations of the first model are as they were");
    }

    // The same model under a new fingerprint (the server no longer makes the context size part of it): told the
    // earlier one, a store finds the files written under it, reads them, and writes under its own.
    {
        const uint64_t renamed = server_prompt_store::hash("model A|any context|5120");
        conversation c = make(1500, 2);
        {
            server_prompt_store store;
            size_t n_other = 0, n_bad = 0;
            ok = store.open(dir, renamed, { model });
            auto found = store.scan(n_other, n_bad);
            ok = ok && found.size() == all.size() && n_other == 0 && n_bad == 0;
            for (size_t i = 0; ok && i < found.size(); ++i) ok = found[i].fingerprint == model && same(store, found[i], all[i]);
            check(ok, "a store that is told an earlier fingerprint of its model finds the files written under it and reads the same bytes");
            char want[40];
            snprintf(want, sizeof(want), "/p-%016llx-", (unsigned long long)renamed);
            ok = write(store, c) && c.entry.fingerprint == renamed && c.entry.seq > all.back().entry.seq &&
                 c.entry.path.find(want) != std::string::npos && same(store, c.entry, c);
            check(ok, "what it writes is newer than those, and goes under its own fingerprint");
        }
        {
            // at the next start: all of them, the old ones first
            server_prompt_store store;
            size_t n_other = 0, n_bad = 0;
            ok = store.open(dir, renamed, { model });
            auto found = store.scan(n_other, n_bad);
            ok = ok && found.size() == all.size() + 1 && n_other == 0 && n_bad == 0 &&
                 found.back().fingerprint == renamed && same(store, found.back(), c);
            check(ok, "at the next start it finds both kinds, the newest last");
            store.remove(found.back());
            check(count_files(dir) == all.size(), "and removes the one it wrote");
        }
        {
            // a store that is not told the earlier fingerprint leaves them alone
            server_prompt_store store;
            size_t n_other = 0, n_bad = 0;
            ok = store.open(dir, renamed);
            auto found = store.scan(n_other, n_bad);
            check(ok && found.empty() && n_other == all.size() && count_files(dir) == all.size(),
                  "a store that is not told the earlier fingerprint takes none of them");
        }
    }

    // Two earlier fingerprints in one directory, each numbered from 1 (what an earlier server left after a change
    // of its context size): the files are listed by age, the files of one fingerprint in the order of their numbers.
    {
        const std::string ages = base + "/ages";
        const uint64_t fa = server_prompt_store::hash("model A|4096|5120");
        const uint64_t fb = server_prompt_store::hash("model A|8192|5120");
        const uint64_t fn = server_prompt_store::hash("model A|any context|5120");
        std::vector<conversation> a, b;
        for (int i = 0; i < 4; ++i) a.push_back(make(200 + 10*i, i%2));
        for (int i = 0; i < 2; ++i) b.push_back(make(300 + 10*i, 1));
        ok = true;
        {
            server_prompt_store store;
            ok = ok && store.open(ages, fa);
            for (int i = 0; i < 3; ++i) ok = ok && write(store, a[i]);
        }
        {
            server_prompt_store store;
            ok = ok && store.open(ages, fb);
            for (int i = 0; i < 2; ++i) ok = ok && write(store, b[i]);
        }
        {
            server_prompt_store store;
            size_t n_other = 0, n_bad = 0;
            ok = ok && store.open(ages, fa);
            store.scan(n_other, n_bad);
            ok = ok && write(store, a[3]) && a[3].entry.seq == 4 && b[1].entry.seq == 2;
        }
        // the dates of the files, in the order they were written
        const auto dated = [] (const conversation & c, long sec) {
            const struct timespec t[2] = { { sec, 0 }, { sec, 0 } };
            return utimensat(AT_FDCWD, c.entry.path.c_str(), t, 0) == 0;
        };
        ok = ok && dated(a[0], 1000) && dated(a[1], 2000) && dated(a[2], 3000) && dated(b[0], 4000) && dated(b[1], 5000) && dated(a[3], 6000);
        check(ok, "two earlier fingerprints wrote in one directory, the second between the files of the first");
        const std::vector<const conversation *> written = { &a[0], &a[1], &a[2], &b[0], &b[1], &a[3] };
        conversation c = make(700, 1);
        {
            server_prompt_store store;
            size_t n_other = 0, n_bad = 0;
            ok = store.open(ages, fn, { fb, fa });
            auto found = store.scan(n_other, n_bad);
            ok = ok && found.size() == written.size() && n_other == 0 && n_bad == 0;
            for (size_t i = 0; ok && i < found.size(); ++i) ok = found[i].path == written[i]->entry.path && same(store, found[i], *written[i]);
            check(ok, "a store that is told both lists their files by age, the oldest first, and not by their numbers");
            ok = ok && write(store, c) && c.entry.seq == 5;
            check(ok, "what it writes has a number above all of them");
            // a file of an earlier fingerprint is removed like its own
            store.remove(found[1]);
            found = store.scan(n_other, n_bad);
            ok = found.size() == written.size() && found[0].path == a[0].entry.path && found[1].path == a[2].entry.path &&
                 found.back().path == c.entry.path && access(a[1].entry.path.c_str(), F_OK) != 0;
            check(ok, "a file of an earlier fingerprint is removed like its own");
        }
        // a date that does not agree with the numbers of its fingerprint does not change the order under it
        ok = dated(a[0], 9000);
        {
            server_prompt_store store;
            size_t n_other = 0, n_bad = 0;
            ok = ok && store.open(ages, fa);
            auto found = store.scan(n_other, n_bad);
            ok = ok && found.size() == 3 && found[0].path == a[0].entry.path && found[1].path == a[2].entry.path && found[2].path == a[3].entry.path;
            check(ok, "under one fingerprint the numbers alone say the order, whatever the dates");
        }
        {
            server_prompt_store store;
            size_t n_other = 0, n_bad = 0;
            ok = store.open(ages, fn, { fa, fb });
            auto found = store.scan(n_other, n_bad);
            const std::vector<const conversation *> want = { &b[0], &b[1], &a[0], &a[2], &a[3], &c };
            ok = ok && found.size() == want.size();
            for (size_t i = 0; ok && i < found.size(); ++i) ok = found[i].path == want[i]->entry.path;
            check(ok, "among several, each fingerprint keeps the order of its numbers");
            for (const auto & e : found) store.remove(e);
            check(count_files(ages) == 0, "all of them removed");
        }
        unlink((ages + "/.lock").c_str());
        rmdir(ages.c_str());
    }

    // files that are not conversations, or not whole
    {
        const std::string unfinished = dir + "/p-00000000000000aa.ikpc.tmp", cut = dir + "/p-00000000000000ab.ikpc",
                          junk = dir + "/p-00000000000000ac.ikpc", foreign = dir + "/notes.txt";
        FILE * f = fopen(unfinished.c_str(), "wb"); fputs("half", f); fclose(f);
        f = fopen(junk.c_str(), "wb"); for (int i = 0; i < 300; ++i) fputc(i, f); fclose(f);
        f = fopen(foreign.c_str(), "wb"); fputs("not ours", f); fclose(f);
        // a copy of a good file without its end
        {
            FILE * in = fopen(all[2].entry.path.c_str(), "rb"); f = fopen(cut.c_str(), "wb");
            std::vector<char> buf(4500);
            const size_t n = fread(buf.data(), 1, buf.size(), in);
            fwrite(buf.data(), 1, n, f); fclose(in); fclose(f);
        }
        server_prompt_store later;
        size_t n_other = 0, n_bad = 0;
        later.open(dir, model);
        auto found = later.scan(n_other, n_bad);
        check(found.size() == all.size() && n_bad == 2 && n_other == 0, "a file cut short and one of noise are not taken for conversations");
        check(access(unfinished.c_str(), F_OK) != 0, "a file that was never finished is removed");
        check(access(foreign.c_str(), F_OK) == 0 && access(cut.c_str(), F_OK) == 0, "what the store did not write, or cannot read, is left where it is");
        unlink(cut.c_str()); unlink(junk.c_str()); unlink(foreign.c_str());
    }

    // a directory that others can write in is refused
    {
        const std::string open_dir = base + "/open";
        mkdir(open_dir.c_str(), 0700);
        chmod(open_dir.c_str(), 0777);
        server_prompt_store s;
        check(!s.open(open_dir, model) && !s.error.empty(), "a directory that other accounts can write in is refused");
        printf("     (the reason given: %s)\n", s.error.c_str());
        chmod(open_dir.c_str(), 0700);
        unlink((open_dir + "/.lock").c_str());
        rmdir(open_dir.c_str());
    }

    // a state that cannot be copied, and a directory without room: nothing is left, and the store goes on
    {
        server_prompt_store store;
        size_t n_other = 0, n_bad = 0;
        store.open(dir, model);
        store.scan(n_other, n_bad);
        conversation c = make(100000, 2);
        const bool written = write(store, c, false);
        check(!written && !store.error.empty() && !store.no_room && count_files(dir) == all.size(), "a state that could not be copied leaves no file");

        struct rlimit old_limit, small = { 1 << 20, RLIM_INFINITY };
        getrlimit(RLIMIT_FSIZE, &old_limit);
        small.rlim_max = old_limit.rlim_max;
        signal(SIGXFSZ, SIG_IGN);
        setrlimit(RLIMIT_FSIZE, &small);
        conversation big = make((size_t)4 << 20, 1);
        const bool written_big = write(store, big);
        setrlimit(RLIMIT_FSIZE, &old_limit);
        check(!written_big && store.no_room && count_files(dir) == all.size(), "no room for a file: the write fails before it starts, says so, and leaves nothing");
        printf("     (the reason given: %s)\n", store.error.c_str());

        conversation after = make(2000, 1);
        check(write(store, after) && !store.no_room && same(store, after.entry, after), "the next conversation is written as usual");
        store.remove(after.entry);

        for (auto & a : all) store.remove(a.entry);
        check(count_files(dir) == 0, "all removed: the directory is empty");
    }
    unlink((dir + "/.lock").c_str());
    rmdir(dir.c_str()); rmdir((base + "/a").c_str()); rmdir(base.c_str());

    printf("%d of %d checks failed\n", n_fail, n_checks);
    return n_fail ? 1 : 0;
}

#else

int main() {
    printf("the prompt cache is not kept in a directory on this system: nothing to check\n");
    return 0;
}

#endif
