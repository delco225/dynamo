// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot action-policy sessions.

use dynamo_runtime::pipeline::BidirectionalStreamingEngine;

pub use dynamo_frontend_protocols::types::experimental::actions::{
    ActionFrame, ActionFrameKind, ActionResponse,
};

/// A [`BidirectionalStreamingEngine`] for robot action policies: one stream per
/// client connection. The frontend forwards each client message as an
/// [`ActionFrame`] and writes each frame the engine yields back to the client.
/// The engine owns the protocol, so the frontend never decodes `data`.
pub type ActionBidirectionalEngine = BidirectionalStreamingEngine<ActionFrame, ActionResponse>;

use dynamo_frontend_protocols::experimental::policy::{
    PolicyOperation, PolicyReply, policy_replies,
};
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, ManyIn, ManyOut, ResponseStream, SingleIn,
    network::egress::push_router::PushRouter,
};
use dynamo_runtime::protocols::annotated::Annotated;
use futures::StreamExt;
use std::sync::Arc;

// Poll through EOF so the route is recorded as completed and releases its occupancy permit.
async fn unary_reply(mut stream: ManyOut<Annotated<PolicyReply>>) -> Option<PolicyReply> {
    let reply = stream.next().await?.data?;
    stream.next().await.is_none().then_some(reply)
}

/// The frontend owns the OpenPI connection. Only individual operations reserve a worker.
pub(crate) struct PolicySessions(pub Arc<PushRouter<PolicyOperation, Annotated<PolicyReply>>>);

#[async_trait::async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<ActionResponse>, anyhow::Error> for PolicySessions {
    async fn generate(
        &self,
        frames: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<ActionResponse>> {
        let context = frames.context();
        let input = frames
            .into_parts()
            .0
            .take()
            .ok_or_else(|| anyhow::anyhow!("session has no input"))?;
        let router = self.0.clone();
        let (owner, reply) = router
            .select_and_dispatch(SingleIn::new(PolicyOperation::Metadata), |_, id| Ok(id))
            .await?;
        let Some(PolicyReply::Metadata {
            data,
            fingerprint,
            generation,
        }) = unary_reply(reply).await
        else {
            anyhow::bail!("policy scheduler returned no metadata");
        };
        let session = context.id().to_owned();
        let stop = context.clone();
        let stream = async_stream::stream! {
            yield ActionResponse::from_data(ActionFrame::binary(data));
            let replies = policy_replies(input, session, |observation| {
                let tagged = observation.tagged;
                let op = SingleIn::new(PolicyOperation::Predict {
                    observation, fingerprint, owner_generation: tagged.then_some(generation),
                });
                let router = &router;
                async move {
                    let result = router.select_and_dispatch_exact(op, tagged.then_some(owner), |_, _| Ok(())).await;
                    if let Ok(((), replies)) = result
                        && let Some(PolicyReply::Prediction(frame)) = unary_reply(replies).await {
                        return frame;
                    }
                    if tagged {
                        ActionFrame::close(Some(1012), Some("policy replica stopped".into()))
                    } else {
                        ActionFrame::text("policy scheduler: unavailable")
                    }
                }
            });
            let stopped = stop.stopped();
            futures::pin_mut!(replies, stopped);
            loop {
                let reply = tokio::select! {
                    biased;
                    _ = &mut stopped => break,
                    reply = replies.next() => match reply { Some(reply) => reply, None => break },
                };
                let closed = reply.kind == ActionFrameKind::Close;
                yield ActionResponse::from_data(reply);
                if closed { break; }
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}
