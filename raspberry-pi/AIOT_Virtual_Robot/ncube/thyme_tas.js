/**
 * Created by Il Yeup, Ahn in KETI on 2017-02-25.
 */

/**
 * Copyright (c) 2018, OCEAN
 * All rights reserved.
 * Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
 * 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
 * 3. The name of the author may not be used to endorse or promote products derived from this software without specific prior written permission.
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

// for TAS
var net = require('net');
var ip = require('ip');

var socket_arr = {};
exports.socket_arr = socket_arr;

var tas_buffer = {};
exports.buffer = tas_buffer;

var t_count = [];
t_count.push(0);
t_count.push(0);
t_count.push(0);

var MAX_SEND = 10000;

function test_timer_upload_action() {
    if (sh_state == 'crtci') {
        var num = parseInt(Math.random() * 2.9);
        if(t_count[num] < MAX_SEND ) {
            var content = JSON.stringify({value: 'TAS' + t_count[num]++});
            var parent = conf.cnt[num].parent + '/' + conf.cnt[num].name;
            sh_adn.crtci(parent, num, content, function (status) {
                console.log('x-m2m-rsc : ' + status + ' <----');
            });
        }

        var gap = parseInt(10 + Math.random() * 30);
        setTimeout(function () {
            test_timer_upload_action();
        }, gap);
    }
    else {
        setTimeout(function () {
            test_timer_upload_action();
        }, 1000);
    }
}

var _server = null;
exports.ready = function tas_ready () {
    if(_server == null) {
        _server = net.createServer(function (socket) {
            console.log('socket connected');
            socket.id = Math.random() * 1000;
            tas_buffer[socket.id] = '';
            socket.on('data', tas_handler);
            socket.on('end', function() {
                console.log('end');
            });
            socket.on('close', function() {
                console.log('close');
            });
            socket.on('error', function(e) {
                console.log('error ', e);
            });
        });

        _server.listen(conf.ae.tasport, '127.0.0.1', function() {
            console.log('TCP Server (127.0.0.1) for TAS is listening on port ' + conf.ae.tasport);
        });

        if(conf.sim == 'enable') {
            setTimeout(test_timer_upload_action, 1000);
        }
    }
};

function tas_handler (data) {
    const clientSocket = this;

    tas_buffer[clientSocket.id] += data.toString();

    var data_arr = tas_buffer[clientSocket.id].split('<EOF>');

    if (data_arr.length >= 2) {
        for (var i = 0; i < data_arr.length - 1; i++) {

            var line = data_arr[i];

            tas_buffer[clientSocket.id] =
                tas_buffer[clientSocket.id].replace(line + '<EOF>', '');

            var jsonObj = JSON.parse(line);
            const ctname = jsonObj.ctname;
            var content = jsonObj.con;

            socket_arr[ctname] = clientSocket;

            console.log('----> got data for [' + ctname + '] from tas ---->');

            if (jsonObj.con == 'hello') {
                clientSocket.write(line + '<EOF>');
            }
            else {
                if (sh_state == 'crtci') {
                    for (var j = 0; j < conf.cnt.length; j++) {

                        if (conf.cnt[j].name == ctname) {

                            var parent =
                                conf.cnt[j].parent + '/' +
                                conf.cnt[j].name;

                            sh_adn.crtci(parent, j, content, function (status, res_body) {

                                console.log('<---- x-m2m-rsc : ' + status + ' <----');

                                if (status == 5000) {
                                    sh_state = 'crtae';
                                }

                                var result = {
                                    ctname: ctname,
                                    con: status
                                };

                                if (!clientSocket.destroyed && clientSocket.writable) {
                                    clientSocket.write(
                                        JSON.stringify(result) + '<EOF>'
                                    );
                                }

                            });

                            break;
                        }
                    }
                }
            }
        }
    }
}


// Inactive external helper omitted from this review copy.



















































exports.noti = function(path_arr, cinObj) {
    var cin = {};
    cin.ctname = path_arr[path_arr.length-2];
    cin.con = (cinObj.con != null) ? cinObj.con : cinObj.content;
    delete cinObj;
    cinObj = null;

    if(cin.con == '') {
        console.log('---- is not cin message');
    }
    else {
        //console.log(JSON.stringify(cin));
        console.log('<---- send to tas');

        if (socket_arr[path_arr[path_arr.length-2]] != null) {
            socket_arr[path_arr[path_arr.length-2]].write(JSON.stringify(cin) + '<EOF>');
        }
        delete cin;
        cin = null;
    }
};
