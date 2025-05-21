// parsers/IEX/src/iex_parser.cpp

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <ctime>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <string>
#include <algorithm>
#include <unordered_set>
#include "decode_messages.h"

using namespace std;

class BasicPcapParser {
private:
    string filename;
    string output_filename;

    // Buffers for batched output
    string trade_messages;
    string prl_messages;

    // Streams for writing outputs
    ofstream output_filenames;
    ofstream trades_output_file;
    ofstream prl_output_file;

    // Timing
    time_t start_parse_time;

    // Input PCAP stream
    ifstream input_file;

    // Hard-coded set of the 100 symbols to emit
    const unordered_set<string> symbols_set {
        "AAPL","MSFT","GOOGL","AMZN","META","NVDA","TSLA","AMD","INTC","AVGO",
        "QCOM","NFLX","ADBE","CRM","ORCL","IBM","CSCO","TXN","MU","SHOP",
        "PYPL","JNJ","PFE","MRK","LLY","ABBV","BMY","UNH","CVS","CI",
        "ELV","HUM","WMT","COST","TGT","HD","LOW","MCD","SBUX","KO",
        "PEP","PG","CL","WBA","XOM","CVX","COP","SLB","MPC","PSX",
        "VLO","OXY","HES","EOG","FANG","APA","HAL","PXD","SPGI","ICE",
        "NDAQ","GS","JPM","BAC","C","MS","SCHW","AXP","V","MA",
        "BLK","BRK.B","LMT","RTX","BA","NOC","GD","CAT","DE","HON",
        "GE","MMM","ETN","EMR","UNP","NSC","CSX","FDX","UPS","DAL",
        "UAL","AAL","LUV","TSCO","DG","ROST","TJX","AZO","ORLY","ADP"
    };

    struct PcapPacketHeader {
        uint32_t ts_sec;
        uint32_t ts_usec;
        uint32_t incl_len;
        uint32_t orig_len;
    };

public:
    BasicPcapParser(const string& filename,
                    const string& output_filename,
                    const string& /*ignored*/) :
        filename(filename),
        output_filename(output_filename)
    {
        // Ensure your VM's timezone is set to America/New_York
        // so localtime() yields the correct Eastern Time.
    }

    // Unpack the 16-byte PCAP packet header into our struct
    void unpackPcapPacketHeader(const vector<uint8_t>& buf,
                                PcapPacketHeader& header) {
        memcpy(&header, buf.data(), sizeof(PcapPacketHeader));
    }

    // Parse up to max_packets_to_parse (-1 = no limit)
    int parse(int max_packets_to_parse) {
        input_file.open(filename, ios::binary);
        if (!input_file.is_open()) {
            cerr << "Error: Unable to open file " << filename << endl;
            return -1;
        }

        // Prepare outputs
        output_filenames.open(output_filename + ".txt");
        trades_output_file.open(output_filename + "_trd.csv");
        prl_output_file.open(output_filename + "_prl.csv");

        trades_output_file << "Packet Capture Time,Send Time,Message ID,"
                              "Raw Timestamp,Tick Type,Symbol,Size,Price,"
                              "Trade ID,Sale Condition\n";
        prl_output_file << "Packet Capture Time,Send Time,Message ID,"
                             "Raw Timestamp,Tick Type,Symbol,Price,Size,"
                             "Record Type,Flag,ASK\n";

        output_filenames << output_filename + "_trd.csv\n"
                         << output_filename + "_prl.csv\n";
        output_filenames.close();

        start_parse_time = time(nullptr);
        cout << "Filtering to " << symbols_set.size()
             << " symbols, market hours, 100ms resolution. Starting @ "
             << put_time(localtime(&start_parse_time), "%c") << endl;

        // Skip PCAP global header
        input_file.ignore(24);

        int num_packets = 0;
        while (true) {
            double time_f = read_packet();
            num_packets++;

            if ((max_packets_to_parse != -1 && num_packets > max_packets_to_parse)
                || time_f == -1) {
                // Flush any remaining buffers
                trades_output_file << trade_messages;
                prl_output_file   << prl_messages;
                trades_output_file.close();
                prl_output_file.close();
                return 0;
            }

            if (num_packets % 10000000 == 0) {
                trades_output_file << trade_messages;
                prl_output_file   << prl_messages;
                trade_messages.clear();
                prl_messages.clear();
                time_t pkt_t = static_cast<time_t>(time_f);
                cout << "Parsed " << num_packets
                     << " packets: "
                     << put_time(localtime(&pkt_t), "%c") << endl;
            }
        }
    }

private:
    double read_packet() {
        // Read PCAP packet header (16 bytes)
        char hdr_buf[16];
        input_file.read(hdr_buf, 16);
        if (input_file.eof() || input_file.gcount() != 16) {
            cout << "End of file reached... terminating!" << endl;
            return -1;
        }

        PcapPacketHeader hdr;
        unpackPcapPacketHeader(
            vector<uint8_t>(hdr_buf, hdr_buf + 16), hdr);

        // Compute raw timestamps
        double t_sec = hdr.ts_sec + hdr.ts_usec * 1e-6;
        uint64_t t_ns  = uint64_t(hdr.ts_sec) * 1'000'000'000ULL
                       + uint64_t(hdr.ts_usec) *   1'000ULL;

        // Skip Ethernet/IP/UDP headers (42 bytes)
        if (hdr.incl_len < 42) return t_sec;
        input_file.ignore(42);

        // Read IEX payload
        vector<char> payload(hdr.incl_len - 42);
        input_file.read(payload.data(), hdr.incl_len - 42);
        parse_iex_payload(payload, t_ns);

        return t_sec;
    }

    void parse_iex_payload(const vector<char>& payload,
                           uint64_t pkt_ns) {
        uint16_t payload_len, msg_count;
        long long send_time;
        memcpy(&payload_len, &payload[12], 2);
        memcpy(&msg_count,   &payload[14], 2);
        memcpy(&send_time,   &payload[32], 8);

        if (payload.size() != size_t(payload_len + 40))
            throw runtime_error("Bad IEX payload length");

        const vector<char> msgs(payload.begin() + 40, payload.end());
        size_t offset = 0;
        for (int i = 0; i < msg_count; ++i) {
            uint16_t mlen;
            memcpy(&mlen, &msgs[offset], 2);
            vector<char> single(
                msgs.begin() + offset + 2,
                msgs.begin() + offset + 2 + mlen
            );
            parse_iex_message(single, pkt_ns, send_time);
            offset += 2 + mlen;
        }
    }

    void parse_iex_message(const vector<char>& msg,
                           uint64_t pkt_ns,
                           long long send_time) {
        // Convert pkt_ns to local time (America/New_York via VM tz)
        time_t secs = pkt_ns / 1'000'000'000ULL;
        tm local = *localtime(&secs);

        // Market hours check: 09:30–16:00
        if ((local.tm_hour < 9) ||
            (local.tm_hour == 9 && local.tm_min < 30) ||
            (local.tm_hour > 16))
        {
            return;
        }

        // Bucket into 100ms intervals
        uint64_t bucket_ns = (pkt_ns / 100'000'000ULL) * 100'000'000ULL;

        char mt = msg[0];
        if (mt == 'T') {
            auto pm = parse_trade_report_message(msg);
            if (symbols_set.count(pm.second)) {
                trade_messages +=
                  to_string(bucket_ns) + "," +
                  to_string(send_time) + "," +
                  pm.first + "\n";
            }
        }
        else if (mt == '8' || mt == '5') {
            auto pm = parse_price_level_update(msg);
            const string flag = (mt == '5' ? "1" : "0");
            if (symbols_set.count(pm.second)) {
                prl_messages +=
                  to_string(bucket_ns) + "," +
                  to_string(send_time) + "," +
                  pm.first + "," +
                  flag + "\n";
            }
        }
    }
};

int main(int argc, char* argv[]) {
    if (argc < 4) {
        cerr << "Usage: " << argv[0]
             << " <stdin-pcap> <output-prefix> <symbols-file (ignored)>\n";
        return 1;
    }

    BasicPcapParser parser(argv[1], argv[2], argv[3]);
    parser.parse(-1);

    cout << "Finished parsing." << endl;
    return 0;
}
